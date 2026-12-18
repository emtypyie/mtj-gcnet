"""Every tunable number in one place. docs/gap-F-reference.md explains each one and its source.

Change values here (or override from the command line) rather than inside the modules.
"""
from dataclasses import dataclass, field, asdict


@dataclass
class DataConfig:
    n_train_traj: int = 20_000          # Origer & Izzo used 400,000; start small (study plan 2.2)
    n_eval_traj: int = 1_000            # held-out set, delta = 1e-3 (2404.16908)
    n_samples: int = 100                # samples per trajectory (2404.16908)
    n_endgame: int = 0                  # extra samples in the last 5% of each trajectory (train only)
    deltas_train: tuple = (1e-3, 8e-2)  # costate perturbation bundles, split 50/50 (2404.16908)
    delta_eval: float = 1e-3
    c_max: float = 0.07                 # back-propagation time = (1 + U[0, c_max]) * T_nominal
    seed: int = 0


@dataclass
class TrainConfig:
    n_hidden: int = 128
    n_layers: int = 3
    epochs: int = 500                   # 2404.16908
    batch_size: int = 4096              # our choice (not stated in paper); large batch = fast on GPU
    lr: float = 5e-5                    # 2404.16908 (Adam). Scaled with batch size: see reference doc
    lr_scale_with_batch: bool = True    # lr * batch_size/256 (our choice, documented)
    plateau_patience: int = 10          # cut LR by 90% after 10 epochs without improvement (2404.16908)
    plateau_factor: float = 0.1
    val_fraction: float = 0.2           # 80/20 split (2404.16908)
    seed: int = 0


@dataclass
class FlightConfig:
    n_flights: int = 500                # 2404.16908 "batch of 500"
    dt: float = 0.01                    # RK4 step in time units (~0.58 days)
    mode: str = "continuous"            # "continuous" (paper) or "zoh" (accelerator)
    control_dt: float = 0.05            # ZOH control interval (~2.9 days), fixed in week 4
    tol_pos_km: float = None            # success tolerance, frozen in week 4 from the ideal net
    tol_vel_ms: float = None


@dataclass
class RefineConfig:
    """Stage 2: Neural-ODE refinement through the flight dynamics (2404.16908 Eq. 17-20).
    The paper gives no batch size, iteration count or learning rate: all values here are ours."""
    pool: str = "narrow"                # start states: "narrow" = delta 1e-3 bundle only, "all" = both bundles
    mode: str = "zoh"                   # refine in the mode we deploy on the accelerator
    dt: float = 0.05                    # RK4 step during refinement = control_dt (one RK4 step per hold).
                                        # Expert integration error at 0.05 is ~1.7e3 km (vs 2.7 km at 0.01),
                                        # far below the current ~3.6e6 km miss and ~6x cheaper. Drop to 0.01
                                        # once the refined miss nears ~1e4 km. Final flights (04_fly) stay at 0.01.
    iterations: int = 1000
    batch_flights: int = 512            # start states per gradient step; large because GPU cost is launch-bound
                                        # (~1.6 GB activations at dt 0.05; use 128 on CPU)
    optimizer: str = "linesearch"       # "linesearch" (normalised step + backtracking; faster per wall-clock in our test) or "adam"
    ls_step0: float = 1e-4              # initial line-search step (norm of the whole-parameter step)
    lr: float = 3e-7                    # Adam only. Checked 11 Dec: loss rises for steps > ~1e-4 in norm,
                                        # and Adam lr 1e-5 already moves ~2e-3 in norm, so keep it tiny
    plateau_patience: int = 5           # counted in validations, not iterations
    plateau_factor: float = 0.3
    min_lr: float = 1e-7
    grad_clip: float = 1.0              # global grad-norm clip (long flights can blow up gradients)
    w_pos: float = 1.0                  # loss weights on non-dimensional position / velocity error
    w_vel: float = 1.0
    n_val: int = 500                    # validation flights, split off the training pool
    val_every: int = 20
    float64: bool = False
    seed: int = 0


@dataclass
class MTJConfig:
    """Defaults for the simulated MTJ crossbar (implemented in week 6, not yet used)."""
    r_p_ohm: float = 6e3
    tmr: float = 1.50                   # 150 %
    tmr_grid: tuple = (0.5, 0.7, 1.0, 1.5, 2.0)
    device_sigma: float = 0.05          # log-normal spread of R_P and R_AP (sigma/mu)
    read_noise: float = 0.01            # Gaussian, fraction of cell current per read
    weight_bits: int = 8                # signed, bit-sliced onto binary cells
    encoding: str = "differential"      # or "reference"
    subtract_before_adc: bool = True
    dac_bits: int = 7
    adc_bits: int = 9
    adc_bits_grid: tuple = (4, 5, 6, 7, 8, 9)
    rows_per_read: int = 32
    rows_grid: tuple = (16, 32, 64, 128)
    adc_clip_percentile: float = 99.9
    # write errors (RQ3), see gap E Part E-4
    wer_mean: float = 0.0
    wer_grid: tuple = (1e-7, 1e-6, 1e-5, 1e-4)   # realised (post write-verify) rate; mema 12 Dec, see docs/gap-E-error-model.md
    wer_ratio: float = 1.0              # p(AP->P) / p(P->AP)
    wer_ratio_grid: tuple = (0.01, 0.1, 1.0, 10.0, 100.0)
    wer_lognormal_sigma: float = 0.5
    programming: str = "reset_then_write"   # or "overwrite"; gapE adds "reset_ap_then_write", "iid"
    # gap E error model (gcnet/mtj_errors.py, docs/gap-E-error-model.md); "basic" = inline mtj.py model
    wer_model: str = "basic"            # "basic" | "gapE"
    ber_match: str = "exact"            # gapE: "exact" | "expected" | "none" (none: wer_mean = p(P->AP))
    write_verify_retries: int = 0       # gapE, ber_match="none": raw rate p -> p^(retries+1)
    overwrite_prev_p: float = 0.5       # gapE overwrite: probability a cell previously held P
    backhop_frac: float = 0.0           # gapE: fraction of back-hopping cells (sweep 0.001-0.05)
    backhop_floor: float = 0.015        # gapE: their error floor (Devolder 2006.05108)
    backhop_dir: str = "P->AP"          # gapE: direction that has the floor
    read_disturb_p: float = 0.0         # gapE: one-way flip prob. per cell per read (sweep 1e-6-1e-3)
    read_disturb_dir: str = "AP->P"     # STT: AP->P, SOT: P->AP (Cho & Gupta 2306.05219)
    # top-slice write protection (RQ3 fix); 0 / 0.0 keeps today's behaviour exactly
    protect_top_slices: int = 0         # gapE: reduce the write-error rate on the top-k magnitude slices
    protect_factor: float = 0.0         # gapE: their rate multiplier (0.0 = perfect extra verify)
    # temperature (RQ4)
    temp_c: float = 25.0
    temp_grid_c: tuple = (25, 50, 75, 100, 125)
    tmr_scale_at_125c: float = 0.7      # 2309.09797
    recalibrate_adc: bool = False
    n_chips: int = 20


@dataclass
class EvolutionConfig:
    """RQ5: gradient-free fine-tuning on a flawed chip (see study plan section 3.5)."""
    method: str = "cma-es"              # "cma-es" (subset) or "es" (antithetic Gaussian ES, all params)
    target: str = "biases+output"       # cma-es only: "biases+output" (~771 params) or "all"
    popsize: int = 32
    generations: int = 200
    sigma0: float = 5e-6                # per-parameter noise std / CMA step; calibrate first (11_evolve --calibrate)
    n_fitness_flights: int = 64         # start states resampled each generation from the "narrow" train pool
    n_val: int = 500                    # held-out validation flights (same split logic as refine.py)
    val_every: int = 10
    dt: float = 0.05
    mode: str = "zoh"
    pool: str = "narrow"
    w_pos: float = 1.0
    w_vel: float = 1.0
    es_lr: float = 3e-7                 # Adam lr on the ES mean; keep total step ~<1e-4 (see refine notes)
    seed: int = 0


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    flight: FlightConfig = field(default_factory=FlightConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
    mtj: MTJConfig = field(default_factory=MTJConfig)
    evo: EvolutionConfig = field(default_factory=EvolutionConfig)

    def to_dict(self):
        return asdict(self)
