# Physics primer: acousto-optic deflectors, the 3D AODL, and moving tweezer arrays

**Audience:** the agent (or person) who continues building, testing and tuning the
`aodl_array_transport` RL task. This document is *task-builder background*. It describes the
solution physics in detail, so **none of it may ever be copied into `context.zip`, the
prompt, or any solver-facing file** (see `HANDOFF_README.md` → "The no-hints rule").

Primary reference: Lu, Song, Xiang, Ho, Lee, Yan & Stamper-Kurn, *"Astigmatism-free 3D
Optical Tweezer Control for Rapid Atom Rearrangement"*, arXiv:2510.11451. Equation labels
`S#` refer to its Supplement. The original repository's docs (in
`reference_material/aodl_repo/docs/`) go deeper; `PLAN.md` §1 and `theory_waveform.md` are
the best follow-ups to this primer.

---

## 1. Why anyone cares: tweezer arrays for neutral atoms

Neutral-atom quantum computers hold single atoms (Rb, Cs, Sr, Yb…) in **optical tweezers**:
tightly focused laser spots, red-detuned so atoms are attracted to the intensity maximum.
A typical spot has a 1/e² waist w₀ ≈ 1 µm and a Rayleigh range z_R = πw₀²/λ of a few µm.
Hundreds of tweezers are arranged in a grid and **moved while carrying atoms** to
rearrange defects, shuttle qubits between zones, and so on.

During transport an atom only survives if its trap stays good:

- **Position fidelity:** the trap must be where the plan says. An error that is small
  compared with w₀ still heats the atom if it changes quickly.
- **Shape and aberration:** a defocused, astigmatic or elliptical trap is shallower and has
  the wrong trap frequencies. The Strehl ratio (peak intensity ÷ diffraction-limited peak)
  is the usual one-number summary.
- **Uniformity:** all traps should be equally deep. Peak intensities across the array are
  compared by coefficient of variation (CV = std/mean) and min/max ratio.
- **Temporal stability:** trap depth must not flicker during the move, because intensity
  noise at trap frequencies causes parametric heating.
- **No stray spots:** a "ghost" tweezer can capture or kick atoms.

Those are exactly the axes the task's grader measures.

## 2. One acousto-optic deflector (AOD)

An AOD is a crystal (here TeO₂, slow shear mode, v ≈ 650 m/s) with a piezo transducer
glued to one face. An RF drive V(t) near f₀ = 100 MHz launches an acoustic wave that
travels across the optical aperture (D = 7.5 mm). The wave is a moving phase grating with
period Λ = v/f. Light diffracts into orders; we use the +1 order.

Key relations (small angles):

- **Deflection ∝ frequency:** the +1 order leaves at angle θ ≈ λf/v. After an objective of
  focal length F, that is a lateral focal-plane shift `X = λF·f/v`. At the task's defaults
  (λ = 1030 nm, F = 6.5 mm, v = 650 m/s): **1 MHz of detuning ≈ 10.3 µm.**
- **Multi-tone = multi-spot:** drive a sum of tones and you get one diffracted beam per
  tone. This is how a 1D row of tweezers is made from one AOD.
- **Amplitude → efficiency:** in the thin-grating picture the transmitted field is
  `exp(i·C·V(t − u/v))`, and the +1 order amplitude is ∝ J₁(C·a) for a tone of amplitude a.
  Weak drive is approximately linear in a; it saturates near Ca ≈ 1.8.
- **Intermodulation (intra-AOD mixing):** with several tones, the nonlinearity of
  `exp(iCV)` produces products at f_i + f_j − f_k (IM3) that land in band and make ghost
  spots and per-trap intensity errors. The standard mitigation is spreading tone phases
  (Schroeder phases, Eq. S23/S28) and keeping drive moderate.
- **Bandwidth:** the transducer and Bragg condition only diffract efficiently within a band
  around f₀. In this task the first-order passband is flat within ±11.5 MHz and zero beyond
  ±14.375 MHz.

### 2.1 The traveling wave and the "retarded window" — the central idea

The acoustic wave takes **τ = D/v ≈ 11.5 µs** to cross the aperture. At time t, the point u
of the aperture carries the RF that was emitted at time `t − (distance from transducer)/v`.
The optical beam therefore sees not the instantaneous RF but a **window of the RF history**
spread across the aperture. Everything below follows from that:

- **Delay:** the beam centre sees RF emitted about D/(2v) ≈ 5.8 µs earlier (plus any
  electronic and transducer latency). If you want the spot somewhere at time t, you have to
  emit the corresponding frequency **ahead of time**. A solver that ignores this lags the
  target during acceleration, which shows up as position error.
- **Chirp = cylindrical lens:** if the frequency is ramping (ḟ ≠ 0), different parts of the
  aperture carry different frequencies, so the deflection angle varies linearly across the
  beam. That is a quadratic phase, i.e. a **cylindrical lens** of dioptric power
  `P = λḟ/v²`. Its sign does **not** depend on the sound direction. A single swept AOD
  therefore defocuses the spot along one axis (astigmatism).
- **Startup / irising:** when a waveform starts, the aperture fills over τ, which is the
  dark-then-bright transient. Amplitude envelopes that vary on the scale of τ "iris" the
  beam.
- **Higher order:** the second derivative of frequency (f̈) gives a coma-like cubic phase. Smooth (minimum-jerk) trajectories keep
  it small.

## 3. Crossed AODs and the 4-channel AODL

Two AODs at 90° (x and y) make a 2D grid: the x-AOD with M tones gives columns, the y-AOD
with N tones gives rows, and the product gives an M×N array (inter-AOD products are
automatic, because the pupil is a product of the per-AOD transmissions).

The **AODL** uses **four** AODs, two per axis with **counter-propagating** sound:

| Channel | Sound direction | Typical role |
|---|---|---|
| `Ax` | −x | x-AOD #1 |
| `Bx` | +x | x-AOD #2 |
| `Ay` | −y | y-AOD #1 |
| `By` | +y | y-AOD #2 |

All four apertures are imaged onto each other (ideal 4f) and onto the objective's back focal
plane. The point of the counter-propagating pair is that **deflection and lensing separate**:

- Deflection along x depends on the *difference* of the two x-channel frequencies, because
  their sound runs in opposite directions: `X = (λF/v)·(f_Bx − f_Ax)`.
- Lens power depends on the *sum* of the chirp rates, because the lens sign is independent
  of direction.

Paper Table I control mapping (equal v on all crystals):

| Quantity | Expression |
|---|---|
| X position | X = (λF/v)(f_Bx − f_Ax) |
| Y position | Y = (λF/v)(f_By − f_Ay) |
| Z (mean focus) | Z̄ = ½ (λF²/v²)(ḟ_Ax + ḟ_Bx + ḟ_Ay + ḟ_By) |
| Astigmatic interval | ΔF = (λF²/v²)(ḟ_Ax + ḟ_Bx − ḟ_Ay − ḟ_By) |

So the AODL has three useful degrees of freedom (X, Y, Z), and **astigmatism-free** control
means keeping ΔF = 0, i.e. matching x- and y-chirps.

Consequences that matter for the task:

1. **Moving without aberration (planar task).** If only one channel per axis is swept to
   move the array, that channel's chirp is a cylindrical lens: the moving array goes
   astigmatic and defocused. The fix is to **split the motion between A and B** with opposite
   frequency changes (f_A ↓, f_B ↑), so the chirps cancel in the lens sum. With unequal
   crystal velocities the split is not 50/50: the reference uses
   `κ_c = v_c² / (λF(v_A + v_B))`. Plus the **lead** (emit early by latency + D/2v).
2. **Holding a z offset (displaced task).** A static focus offset needs a **constant chirp
   on all four channels**: Z = 10 µm needs ≈ 48.5 MHz/ms per channel at the defaults. The
   frequencies walk steadily across the band, and after a couple of hundred µs they run off
   the edge of the passband.
3. **Permanent z offset → fading-Shepard tones (Eqs. S24–S28).** To hold Z indefinitely,
   tones are *recycled*: each tone sweeps across the band and, before reaching the edge,
   fades out while a replacement tone, one array pitch away, fades in on the other side.
   This is a "Shepard tone" ladder, the acoustic analogue of an endlessly rising pitch. Done
   naively, the hand-over dims or brightens traps and creates **shadow tweezers**:
   inter-AOD products of fading tones landing between sites, which interfere when frequency
   degenerate. The paper fixes this with cos^p fade envelopes (cos² + sin² = 1 keeps
   in-array power constant), duty η, and **interlacing** the x and y fade zones (offset ½)
   so hand-overs on the two axes don't coincide. The A channel carries the fading window
   (p_A = 1) and B a rectangular one (p_B = 0) so array intensity stays constant.
4. **Beat notes.** Different tones differ in optical frequency by MHz, so traps fed by
   several frequency components beat. Atoms and cameras average over those beats. The
   grader uses a 10 µs exposure in a frame that co-moves with the target (the shortest
   window that cancels the 1.0/1.3 MHz lattice beats of the array pitch).

## 4. The focal field (what the simulator computes)

The objective Fourier-transforms the pupil. At defocus Z (Eq. S11):

    U(X,Y,Z,t) ∝ ∬ U_in(x,y) · P(x,y,t) · exp(−ik(xX + yY)/F) · exp(−ikZ(x²+y²)/(2F²)) dx dy

where P is the product of the four AODs' first-order transmissions, each evaluated on the
retarded RF window. With a 2.0 mm Gaussian input, w₀ ≈ 1.07 µm and z_R ≈ 3.5 µm at
1030 nm.

The task's simulator `tweezerlab` (copied from the first-draft `aodstack`, itself rebuilt
from the repo's FFT checker) does this **from samples**, with no closed forms:
band-limited reconstruction of each 625 MS/s channel → retarded-time acoustic field per
crystal → thin grating `exp(i·index·V)` with all orders and mixing kept → +1-order
selection in spatial frequency (the passband) → aperture-limited Gaussian → paraxial
propagation to any (x, y, z). It was validated against the repo's engine and checker
(about 1e-7 agreement in the complex field where both are exact; closed-form checks of
deflection per MHz, focus shift per chirp rate, aperture fill time and diffraction
efficiency all agree). See `task_package/README_for_task_author.md` for the validation
log of the first draft.

## 5. The hidden per-instance device (what the solver must calibrate)

Each task instance has an installed unit that deviates from the datasheet. The solver only
sees noisy, gated 12-bit camera frames (`env.probe`). Per `tweezerlab/device.py`:

| Hidden quantity | Range | Physical origin | What goes wrong if ignored |
|---|---|---|---|
| Acoustic velocity per crystal | ±1.5 % (crystals agree to ±0.3 %) | crystal temperature / cut | MHz→µm scale wrong (position error grows with distance), chirp→Z scale wrong, wrong A/B split → residual lens |
| RF-to-aperture latency per channel | 0.4–2.4 µs | cables, AWG pipeline, transducer | wrong lead → position lag during motion, A/B timing mismatch → astigmatism |
| Channel gain | 0.85–1.15 | RF amplifier chain | trap power and uniformity wrong |
| Drive-response ripple vs frequency | up to ±11 %, period ≥ 7 MHz | transducer/bond resonance | traps dim/brighten as they move across the band → uniformity and temporal-CV failures |
| Camera centre offset | ±4 µm in x and y | camera not registered to optical axis | calibration is biased unless the axis is measured |
| Focus-stage zero offset | ±3 µm | stage homing | axial target wrong unless the focal plane is found first |

The datasheet-trusting baseline lands 0.5–0.7 µm off target on average (>1 µm worst case)
with about 12 % peak spread, and fails decisively.

How the reference solver calibrates (about 25 probes, under 1 ms of gate time; see the
docstring of `validation/reference_solver.py`):

1. **frame:** all channels at f₀ plus a focus stack → optical axis on the sensor and stage
   zero.
2. **speed:** step each channel through 23 detunings → spot position slope gives v_c;
   spot energy ∝ J₁(κ(f)a)² gives the drive-response shape.
3. **gain:** step amplitudes, fit C·J₁(κa)² → absolute modulation index per channel.
4. **lead:** a slow linear frequency slope (up, then down) → spot position at a known gate
   time gives latency + D/(2v).

It then synthesizes the A/B-split, lead-corrected, response-equalized tone sets, plus a
minimal asymmetric fading-Shepard ladder for displaced instances.

## 6. Handy numbers (task defaults)

| Quantity | Value |
|---|---|
| λ | 1030 nm |
| F (effective) | 6.5 mm |
| Input beam 1/e² radius | 2.0 mm |
| Aperture D | 7.5 mm |
| v (nominal) | 650 m/s |
| Transit τ = D/v | 11.54 µs; beam-centre delay ≈ 5.77 µs |
| f₀ | 100 MHz |
| Passband | flat ±11.5 MHz, zero beyond ±14.375 MHz |
| DAC | 625 MS/s, \|sample\| ≤ 1, full scale = 1.5 rad phase modulation |
| Lateral scale | 1 MHz ≈ 10.3 µm |
| Focus scale | Z = 10 µm needs ≈ 48.5 MHz/ms on all four channels |
| w₀, z_R | ≈ 1.07 µm, ≈ 3.5 µm |
| Array pitch used | 10.3 µm (x) × 13.39 µm (y), i.e. 1.0 / 1.3 MHz tone spacing |
| Absolute trap power | ~1e-7 of input per trap (weak-drive regime; metrics use ppb) |

## 7. Glossary

- **AWG:** arbitrary waveform generator (the DAC producing the RF samples).
- **Detuning:** RF frequency minus f₀.
- **Chirp / frequency slope:** ḟ. In an AOD it acts as a cylindrical lens.
- **Astigmatism:** different focus positions in x and y (the astigmatic interval ΔF).
- **Strehl-like ratio:** measured peak ÷ ideal diffraction-limited peak at the same power.
- **Shepard tones / fading-Shepard ladder:** recycled, cross-faded tone ladders that allow
  an unbounded frequency ramp inside a finite band.
- **Shadow / ghost tweezers:** unwanted spots from inter-AOD products of extra tones or from
  intermodulation.
- **Lead:** emitting the RF early to account for latency plus the acoustic travel to the
  beam centre.
- **Planar / displaced instance:** z_target = 0 versus a permanent nonzero z offset.
