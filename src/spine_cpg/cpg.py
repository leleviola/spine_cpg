"""CPG: catena aperta di oscillatori di Hopf accoppiati.

Ogni oscillatore e' un numero complesso z = x + i y:

    dz_i/dt = (alpha (mu - |z_i|^2) + i w) z_i
              + k (e^{-i phi} z_{i-1} - z_i)      # dal vicino verso la testa
              + k (e^{+i phi} z_{i+1} - z_i)      # dal vicino verso la coda

- Il ciclo limite ha raggio sqrt(mu) e frequenza w = 2 pi f.
- Il termine di accoppiamento si annulla quando la sezione i e' in ritardo di
  phi rispetto alla i-1: stato di equilibrio = onda viaggiante dalla testa alla
  coda (phi > 0). Con phi < 0 l'onda va al contrario.
- L'uscita normalizzata di ogni oscillatore e' Re(z_i)/sqrt(mu) in [-1, 1].
"""
import numpy as np


class HopfChain:
    def __init__(self, n, freq=1.0, mu=1.0, alpha=20.0, k=10.0,
                 phase_lag=0.0, init="locked", seed=0):
        self.n = n
        self.freq = freq
        self.mu = mu
        self.alpha = alpha
        self.k = k
        self.phase_lag = phase_lag
        self.reset(init, seed)

    def reset(self, init="locked", seed=0):
        if init == "locked":      # parte gia' sull'onda desiderata
            self.z = np.sqrt(self.mu) * np.exp(-1j * self.phase_lag * np.arange(self.n))
        else:                     # fasi casuali: si sincronizza da solo
            rng = np.random.default_rng(seed)
            self.z = 0.3 * np.exp(1j * rng.uniform(0, 2 * np.pi, self.n))

    def _dz(self, z):
        w = 2 * np.pi * self.freq
        dz = (self.alpha * (self.mu - np.abs(z) ** 2) + 1j * w) * z
        e = np.exp(-1j * self.phase_lag)
        dz[1:] += self.k * (e * z[:-1] - z[1:])
        dz[:-1] += self.k * (np.conj(e) * z[1:] - z[:-1])
        return dz

    def step(self, dt):
        z = self.z
        k1 = self._dz(z)
        k2 = self._dz(z + 0.5 * dt * k1)
        k3 = self._dz(z + 0.5 * dt * k2)
        k4 = self._dz(z + dt * k3)
        self.z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    @property
    def output(self):
        return self.z.real / np.sqrt(self.mu)

    @property
    def phase(self):
        return np.angle(self.z)
