# Colonna a tendini controllata da CPG — simulazione MuJoCo

Colonna planare di 13 vertebre (0,52 m) con nucleo flessibile, 6 sezioni da 2 giunti,
una coppia di tendini antagonisti per sezione, controllata da una catena di oscillatori
di Hopf. Nuota in un fluido simulato (drag anisotropo di MuJoCo) con un'onda viaggiante.

## Installazione e uso

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                       # installa il pacchetto e le dipendenze
python scripts/check_model.py          # verifica che il modello compili
python experiments/experiments.py all  # tutti gli esperimenti (~2-3 min), risultati in out/
python experiments/experiments.py swim # solo nuoto: figura + GIF
python scripts/viewer.py               # viewer 3D interattivo (serve un display)
```

Altri esperimenti: `cpg`, `tracking`, `sweep`, `turn`, `cocon`. Richiede Python >= 3.10.

![Nuoto libero](docs/swim.gif)

## Struttura

| Percorso | Contenuto |
|---|---|
| `src/spine_cpg/spine_model.py` | `SpineParams` + generatore dell'XML MuJoCo (vertebre, giunti, tendini, attuatori) |
| `src/spine_cpg/cpg.py` | `HopfChain`: catena di oscillatori di Hopf con accoppiamento a sfasamento imposto |
| `src/spine_cpg/sim.py` | `SpineSim`: CPG -> angoli di sezione -> lunghezze dei tendini -> MuJoCo; `GaitParams` |
| `experiments/experiments.py` | esperimenti e grafici (output in `out/`, non versionato) |
| `scripts/viewer.py` | viewer interattivo MuJoCo |
| `scripts/check_model.py` | verifica rapida che il modello compili |
| `docs/` | GIF e grafici di riferimento mostrati nel README |

## Come funziona

1. **CPG.** Ogni sezione ha un oscillatore `z = x + iy`. Il vicino verso la coda è attratto
   a `e^{-iφ}·z_precedente`, quindi lo stato stabile è un'onda dalla testa alla coda con
   `φ = 2π·n_waves / n_sezioni`. L'uscita è `Re(z)`.
2. **Angolo di sezione.** `Θ_s = ampiezza_s · Re(z_s) + offset`. L'ampiezza cresce dalla testa
   alla coda (`amp_head_ratio`). L'offset costante curva il corpo (sterzata).
3. **Tendini.** Una tabella `Θ → lunghezza` per ciascun tendine è costruita con la cinematica
   esatta di MuJoCo (non con l'approssimazione `Δl = d·θ`). Ogni tendine è tirato da un
   attuatore in posizione sulla lunghezza e può solo tirare (forza ≤ 0), come un servo con puleggia.
4. **Co-contrazione.** `cocontraction` accorcia entrambi i tendini della stessa quantità.

Convenzioni: la testa è all'origine, la coda a x negativo, "avanti" = +x. Angolo positivo =
la coda si piega verso +y.

## Parametri principali

`SpineParams` (corpo): `n_sections`, `joints_per_section`, `seg_len`, `tendon_offset` (braccio),
`joint_stiffness` / `joint_damping` (nucleo flessibile), `tendon_kp` / `tendon_kv` / `tendon_fmax`
(servo-tendine), `free_base` (False = testa incastrata).
`GaitParams` (andatura): `freq`, `n_waves`, `amp_joint_deg`, `amp_head_ratio`, `offset_joint_deg`,
`cocontraction`, `backward`, `init` (`"random"` mostra la sincronizzazione spontanea).

## Risultati (configurazione di default)

| Test | Risultato |
|---|---|
| Sincronizzazione CPG da fasi casuali | sfasamento tra vicini → −60,0° in < 1 s |
| Nuoto libero, 1 Hz, 1 lunghezza d'onda | 0,116 m/s = 0,22 lunghezze-corpo/s |
| Fedeltà dell'onda (nuoto libero) | guadagno 0,94–1,00; sfasamento misurato −58…−62° (comandato −60°) |
| Fedeltà dell'onda (testa incastrata) | guadagno 0,75–1,14; sfasamento −48…−83°: la reazione della testa fissa disturba l'onda |
| Sweep 0,5–2 Hz × 0,5–1,5 lunghezze d'onda | da 0,05 a 0,43 lunghezze-corpo/s; il massimo (2 Hz, 0,75) è al bordo della griglia |
| Sterzata, offset ±3° / ±6° per giunto | imbardata ±10 / ±21 °/s, quasi lineare; la velocità sul percorso non cambia |
| Co-contrazione 0 → 4 mm | tensione media 0,45 → 6,5 N, velocità 0,22 → 0,15 lunghezze-corpo/s, ampiezza quasi invariata |

## Limiti noti

- **Planare** (2D, un solo grado di libertà di flessione per giunto): niente flessione 3D, niente torsione.
- **Il fluido è il modello a ellissoide di MuJoCo**: dà drag anisotropo qualitativamente corretto,
  ma le velocità assolute vanno prese come ordine di grandezza, non come previsione.
- **Il tendine è un servo di lunghezza ideale** (`tendon_kp` = 6000 N/m): niente attrito nel passaggio
  dei tendini, niente gioco, niente allentamento dovuto al percorso, niente dinamica del motore.
  Sono i primi effetti da aggiungere prima di costruire l'hardware.
- **Nessun feedback sensoriale**: il CPG è in anello aperto.
- Parametri di rigidezza, smorzamento e geometria sono plausibili per un prototipo da ~0,5 m
  ma non calibrati su un robot reale.

## Prossimi passi

1. Feedback (angoli/tensioni → accoppiamento del CPG) e confronto con l'anello aperto sotto disturbi.
2. Ottimizzazione dei parametri del CPG (CMA-ES) per velocità o efficienza.
3. Attrito di instradamento dei tendini e gioco meccanico nel modello.
4. Passaggio a 4 tendini per sezione (flessione 3D) o a un modello Cosserat (PyElastica).
5. Versione a terra con attrito anisotropo (ruote passive).
