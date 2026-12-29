<p align="center">
  <img src="assets/md_diffusion_suite_header_animated.svg" alt="MD-Diffusion-Suite Animated Header" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Suite-65%20Lua%20Plugins-00c8ff?style=flat-square&logo=lua&logoColor=white" alt="65 Lua Plugins" />
  <img src="https://img.shields.io/badge/Flagships-C%2B%2B20%20%2B%20Python%20%2B%20ComfyUI-38bdf8?style=flat-square" alt="3-Runtime Flagships" />
  <img src="https://img.shields.io/badge/Verify-pytest%20%2B%20IP%20Audit-10b981?style=flat-square" alt="Verification Suite" />
  <img src="https://img.shields.io/badge/License-GPL--3.0-f59e0b?style=flat-square" alt="GPL-3.0" />
</p>

# MD-Diffusion-Suite

Unified public collection of **65 clean, deduplicated diffusion algorithms** (20 Guiders, 19 Schedulers, 25 Solvers, and 1 Shared Commons module) built for **HOT-Step (Lua)**, plus **3-runtime flagship implementations** (header-only **C++20**, pure **Python/NumPy/PyTorch**, and **ComfyUI** custom nodes) for the 5 marquee algorithms in the collection.

---

## 3-Runtime Flagship Highlights

These 5 marquee algorithms ship across all three runtimes (`hotstep/`, `core/*.hpp`, `core/flagship.py`, and `comfyui/nodes.py`) with zero silent runtime crashes and full `pytest` verification:

| Algorithm | Category | Lua Plugin | C++20 Header | ComfyUI Node |
| :--- | :--- | :--- | :--- | :--- |
| **MD Clarity V1** | Guider | `hotstep/guiders/md_clarity_v1.lua` | `core/md_clarity.hpp` | `MDClarityGuider` |
| **MD HT Scheduler v5.1** | Scheduler | `hotstep/schedulers/md_ht_scheduler_V5.1.lua` | `core/md_ht_scheduler.hpp` | `MDHTScheduler` |
| **MD Noise Decay V2** | Scheduler | `hotstep/schedulers/md_noise_decay_V2.lua` | `core/md_noise_decay.hpp` | `MDNoiseDecayScheduler` |
| **MD Spectral Guardrail** | Guider | `hotstep/guiders/md_spectral_guardrail.lua` | `core/md_spectral_guardrail.hpp` | `MDSpectralGuardrail` |
| **MD Confluence V5b** | Solver | `hotstep/solvers/md_confluence_v5b.lua` | `core/md_confluence.hpp` | `MDConfluenceBlend` |

---

## Complete Algorithm Catalog

Badges: `HOT-Step` = native HOT-Step Lua plugin | `New-in-Suite` = newly unified in MD-Diffusion-Suite | `3-Runtime` = also ships in C++20 + Python + ComfyUI.

### Guiders (20)

| File | Display Name | Description | Status |
| :--- | :--- | :--- | :--- |
| `md_adg.lua` | MD ADG | Angle-based dynamic guidance rotating cond toward cond-uncond direction by sigma. | `HOT-Step` |
| `md_apg_V4.lua` | MD APG V4 | Adaptive projected guidance with momentum buffer and norm threshold (memory-optimized). | `HOT-Step` |
| `md_apt.lua` | MD APT | Two-phase temporal phase locker with sigmoid blend across exceptional point. | `New-in-Suite` |
| `md_bucket_brigade_v2.0.lua` | MD Bucket Brigade | Analog delay-style degraded latent feedback for transient glue. | `New-in-Suite` |
| `md_clarity_v1.lua` | MD Clarity V1 | Lightweight post-CFG cleanup: HF Laplacian smoothing, spike clamping, orthogonal projection. | `3-Runtime` |
| `md_custom_noise_V3.lua` | MD Custom Noise V3 | 10-algorithm structured noise injection via post_step (zero-allocation). | `HOT-Step` |
| `md_dislocation_highway.lua` | MD Dislocation Highway | Structural highway detection with cosine-drift shielding along temporal highways. | `New-in-Suite` |
| `md_firefly_ringdown_V2.lua` | MD Firefly Ringdown V2 | Quasi-normal mode exponential decay damping on guidance velocity. | `New-in-Suite` |
| `md_hyperguider.lua` | MD HyperGuider | APG orthogonal projection with perceptual TV sharpness and RMS contrast gating. | `New-in-Suite` |
| `md_liquid_pro.lua` | MD Liquid PRO | Non-Newtonian shear-thickening fluid guidance splitting advective vs frictional regimes. | `New-in-Suite` |
| `md_manifold_guardian.lua` | MD Manifold Guardian | Two-layer manifold protection: scale-invariant tanh soft-clamp and entropy CFG brake. | `New-in-Suite` |
| `md_muon_interferometer.lua` | MD Muon Interferometer | Pulsed sin^2 interference waveform with temporal edge boosting and vacuum decay floor. | `New-in-Suite` |
| `md_phase_inversion_v1_2.lua` | MD Phase Inversion | Anti-phase latent cancellation removing generic AI smoothness with optional detail recovery. | `New-in-Suite` |
| `md_photovoltaic.lua` | MD Photovoltaic Surface | 1D Laplacian surface state isolation and spin-orbit photocurrent transient boost. | `New-in-Suite` |
| `md_pmg.lua` | MD PMG | Perceptual manifold guidance with log-normal sigma glide path preventing high-CFG burnout. | `HOT-Step` |
| `md_smc_cfg.lua` | MD SMC-CFG | Sliding mode control guidance with momentum smoothing and adaptive RMS gain. | `New-in-Suite` |
| `md_spectral_guardrail.lua` | MD Spectral Guardrail | Two-layer post-step guardrail: entropy floor + AOS angle clamping + spectral divergence. | `3-Runtime` |
| `md_storm_guidance.lua` | MD STORM Guidance V2 | Companion STORM guider with sigma-aware CFG tail rolloff and post-step spike clamping. | `HOT-Step` |
| `md_tpg.lua` | MD TPG | Token perturbation guidance shuffling temporal uncond segments to break repetition. | `New-in-Suite` |
| `md_weyl.lua` | MD Weyl | Topological domain wall guidance with Weyl chirality along temporal boundaries. | `New-in-Suite` |

### Schedulers (19)

| File | Display Name | Description | Status |
| :--- | :--- | :--- | :--- |
| `md_brayton.lua` | MD Brayton | Continuous Brayton turbine cycle with double-sigmoid isobaric burn plateau. | `New-in-Suite` |
| `md_causal.lua` | MD Causal | 14 base schedule modes (Karras, AYS, beta, DDIM, SGM, etc.) with LINA time-axis warp. | `HOT-Step` |
| `md_cgl.lua` | MD CGL Minimax | Chebyshev-Gauss-Lobatto minimax clustering steps at high and low sigma endpoints. | `New-in-Suite` |
| `md_frt.lua` | MD FRT | Golden-ratio Fibonacci resonance taper with heavy early drop and gentle tail. | `New-in-Suite` |
| `md_gits.lua` | MD GITS | Boomerang tanh S-curve clustering steps in the high-curvature mid-sigma region. | `New-in-Suite` |
| `md_hap.lua` | MD HAP | Hamiltonian action-principle potential well balancing early stretch and tail compression. | `HOT-Step` |
| `md_ht_scheduler_V5.1.lua` | MD HT Scheduler v5.1 | Coupled HAP + TPT thermodynamic density with density floor, LINA warp, and auto-shift. | `3-Runtime` |
| `md_hyper.lua` | MD Hyper | ART-RL reparameterized power-curve time with SpatialID phase gating. | `New-in-Suite` |
| `md_noise_decay_V2.lua` | MD Noise Decay V2 | 6-algorithm decay curves (polynomial, sigmoidal, piecewise, fourier, exp, gaussian). | `3-Runtime` |
| `md_otto.lua` | MD Otto | 4-stroke Otto engine cycle with isochoric combustion plateau at semantic phase transition. | `New-in-Suite` |
| `md_pam.lua` | MD PAM | Psychoacoustic adaptive masking Gaussian density well in log-sigma space. | `New-in-Suite` |
| `md_plan_aware_yue2.lua` | MD Plan-Aware (YuE2) | Denser high-noise steps in YuE2 NAR chunks overlapping a chosen plan section. | `New-in-Suite` |
| `md_plan_loose_yue2.lua` | MD Plan-Loose (YuE2) | Uniform YuE2 steps with plan conditioning loosened early and locked in later. | `New-in-Suite` |
| `md_plan_overdrive_yue2.lua` | MD Plan Overdrive (YuE2) | Stock uniform YuE2 timesteps with per-step plan strength overdrive curve. | `New-in-Suite` |
| `md_psychoacoustic_v1_2.lua` | MD Psychoacoustic | Complexity-adaptive masking curve scheduler with optional Fibonacci golden-ratio spacing. | `New-in-Suite` |
| `md_qrd_scatter_v2.0.lua` | MD QRD Scatter | Prime quadratic-residue step scattering to eliminate uniform-grid harmonic ringing. | `New-in-Suite` |
| `md_rgt.lua` | MD RGT | Sinh-based Riemannian geodesic trajectory clustering steps in high-sigma structure. | `New-in-Suite` |
| `md_sts.lua` | MD STS | Stirling cycle alternating isothermal leaps and isochoric refinement plateaus. | `New-in-Suite` |
| `md_tpt.lua` | MD TPT | Thermodynamic phase transition thermal capacity model clustering at critical temp. | `HOT-Step` |

### Solvers (25) + Commons (1)

| File | Display Name | Description | Status |
| :--- | :--- | :--- | :--- |
| `commons/md_solver_commons.lua` | MD Solver Commons | Shared batch-aware anchor, tonal lock, look-back smoother, and RMS servo helpers. | `HOT-Step` |
| `md_ancestral_yue2.lua` | MD Ancestral Euler (YuE2) | Single-NFE Euler step with per-step noise re-injection churn for YuE2. | `New-in-Suite` |
| `md_audio_tiled_V2.1.lua` | MD Audio Tiled V2.1 | Tiled audio VAE decode with OLA crossfade, dual-pass merge, LSS, and DSP chain. | `HOT-Step` |
| `md_audio_tiled_core.lua` | MD Audio Tiled Core | Shared helper core for MD Audio Tiled Decoder. | `HOT-Step` |
| `md_confluence_v5b.lua` | MD Confluence V5b | STORM / Trajectory Anchor hybrid with disagreement- and inertia-modulated latent blend. | `3-Runtime` |
| `md_dual_time_v3.lua` | MD Dual-Time V3 | Inner convergence loop sampler using zero-NFE velocity history interpolation. | `New-in-Suite` |
| `md_eigenflow_v2.lua` | MD Eigenflow V2 | PCA trajectory filtering sampler via power iteration on velocity history. | `New-in-Suite` |
| `md_fractional_solver_v1.1.lua` | MD Fractional Solver | Fractional Adams-Bashforth-Moulton predictor-corrector with GL memory kernel. | `New-in-Suite` |
| `md_granular_collider_v2.0.lua` | MD Granular Collider | Shatters velocity into grains spawning intermodulation sidebands inside the ODE. | `New-in-Suite` |
| `md_hamiltonian_v3.lua` | MD Hamiltonian V3 | Energy-conserving momentum-augmented sampler with spectral weighting. | `New-in-Suite` |
| `md_hypercache.lua` | MD HyperCache | Entropy-adaptive model evaluation caching skipping stable steps to cut NFE. | `New-in-Suite` |
| `md_latent_eq_yue2.lua` | MD Latent Channel EQ | YuE2 NAR Euler solver with 8-band per-channel-group velocity gain. | `New-in-Suite` |
| `md_levy_flight_v1.1.lua` | MD Levy Flight | Alpha-stable heavy-tail SDE solver using truncated CMS sampling. | `New-in-Suite` |
| `md_mbsd.lua` | MD MBSD | 3-band spatial-domain spectral decay on x0 prediction with DDIM advance. | `New-in-Suite` |
| `md_omni_relational_V4.lua` | MD OmniRelational V4 | Barbour Best Matching with sigma-adaptive relational weight and look-back smoother. | `New-in-Suite` |
| `md_padic_solver_v1.1.lua` | MD p-Adic Solver | Ultrametric velocity weighting via p-adic distance hierarchy. | `New-in-Suite` |
| `md_pingpong_blend.lua` | MD Pingpong Blend | Full fresh-renoise pingpong sampler tuned for low-step audio runs. | `HOT-Step` |
| `md_pingpong_simple.lua` | MD PingPong Simple | Single-branch ancestral Euler with momentum, noise coherence, and RMS servo. | `HOT-Step` |
| `md_set_entropy.lua` | MD SET | Semantic entropy trajectory with dynamic dt step-sizing from prediction MSE. | `New-in-Suite` |
| `md_storm_core_V4.lua` | MD STORM V4 | Adaptive STORK/DPM++3M hybrid with relational velocity decomposition and stiffness dispatch. | `HOT-Step` |
| `md_thermo_sampler.lua` | MD Thermo Sampler | 4-stage Carnot/Otto thermodynamic cycle solver with optional heat pump post-processing. | `New-in-Suite` |
| `md_tlie_yue2.lua` | MD Timestep Lie (YuE2) | Euler on true schedule while querying YuE2 NAR at an offset timestep. | `New-in-Suite` |
| `md_trajectory_anchor_V5.lua` | MD Trajectory Anchor V5 | Stateful latent path stabilizer with inertia, concept lock, tonal anchor, and RMS servo. | `HOT-Step` |
| `md_vortex_v2.lua` | MD Vortex V2 | Multi-scale curl proxy vorticity damping and enstrophy-tracked shedding. | `New-in-Suite` |
| `md_wasserstein_flow_v1_2_1.lua` | MD Wasserstein Flow | Proximal optimal transport solver with transverse spectral flatness and radial RMS. | `New-in-Suite` |
| `md_wasserstein_yue2.lua` | MD Wasserstein (YuE2) | Single-NFE Euler step with shared proximal latent regularizer tuned for YuE2 NAR. | `New-in-Suite` |

See also: [MD HT Scheduler User Manual](docs/MD_HT_Scheduler_User_Manual.md).

---

## Installation

### 1. HOT-Step (Lua)

Copy the `hotstep/` subfolders directly into your HOT-Step plugins directory:

```text
hotstep/commons/*.lua    -> <HOT-Step>/plugins/commons/
hotstep/guiders/*.lua    -> <HOT-Step>/plugins/guiders/
hotstep/schedulers/*.lua -> <HOT-Step>/plugins/schedulers/
hotstep/solvers/*.lua    -> <HOT-Step>/plugins/solvers/
```

### 2. ComfyUI (Python Custom Nodes)

Clone into your ComfyUI `custom_nodes/` folder and restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/MDMAchine/MD-Diffusion-Suite.git
```

All 5 flagship nodes appear under `MD-Diffusion-Suite/Guiders`, `MD-Diffusion-Suite/Schedulers`, and `MD-Diffusion-Suite/Solvers`.

### 3. C++20 Header-Only & Python Package

Include any `core/*.hpp` header directly with `-std=c++20` (zero external dependencies), or install the Python package locally:

```bash
pip install -e ".[dev]"
pytest -v
```

---

## License

Licensed under the **GNU General Public License v3.0 (GPL-3.0-or-later)**. See [LICENSE](LICENSE) for full terms.

---

## More from MDMAchine Audio

Built by **Alexander Allan (MDMAchine) - A&E Concepts** - [https://mdmachine.audio](https://mdmachine.audio)

- **BOUNCE** - Precision audio bounce & transient dynamics
- **BALANCE** - Spectral balance & studio reference metering
- **hs-link** - Real-time HOT-Step studio bridge
- **STORM-Sampler** - Adaptive stiffness-switching STORK / DPM++3M ODE sampler
- **MD-HAP-Scheduler** - Standalone Hamiltonian Action-Principle scheduler
- **MD-Causal-Scheduler** - Standalone 14-mode + LINA time-warp scheduler
- **MD-Audio-VAE-Tiled** - Tiled audio VAE decoder with OLA crossfade
