# mtj-gcnet

**Closed-Loop Evaluation of Neural Spacecraft Guidance on Non-Ideal MTJ Crossbar Hardware**

Subhadeep Das (emtypyie) · me@emtypyie.in · https://emtypyie.in · ORCID [0009-0008-8412-6239](https://orcid.org/0009-0008-8412-6239)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25371392.svg)](https://doi.org/10.5281/zenodo.25371392)

Paper: preprint on Zenodo, [doi:10.5281/zenodo.25371392](https://doi.org/10.5281/zenodo.25371392). Local copy: [`docs/paper/paper-v1.2.pdf`](docs/paper/paper-v1.2.pdf) (LaTeX source in [`docs/paper/latex/`](docs/paper/latex/))

---

A small neural network can fly a spacecraft. It reads the state and outputs a thrust direction. People have proposed running these guidance networks on analog in-memory chips, but they only checked each output against the optimal one (open-loop). I put the network's weights on a simulated magnetic tunnel junction (MTJ) crossbar and flew the whole 5-year low-thrust transfer with the chip in the loop.

**Headline result:** a plain 8-bit MTJ chip misses the target by tens of millions of km, even though its per-step error looks tiny. With a time margin, chip-aware training and a one-time per-chip calibration, chips with 0.5% cell spread deliver **95–100% of flights** to within 300,000 km of the target.

Everything here is simulation. No hardware was built.

![Top view of 100 flights on one simulated chip](docs/paper/figures/trajectory-topview.png)

*100 held-out flights on one simulated chip with 0.5% cell spread. Blue arrived, red missed. Without calibration every flight misses, and after calibration all of them arrive. Read noise and an uncorrected 5 °C temperature change break it again.*

## What I found

1. **Open-loop error does not predict mission success.** Per flight, the correlation between open-loop error and final miss is about zero (Spearman −0.02 to 0.14). An ideal 8-bit chip with a median open-loop error of only 2×10⁻⁴ pushes the median miss from 101,000 km to 72 million km. The network needs about 14-bit weights to get close to the software version.
2. **For write errors, count and bit position matter, direction doesn't.** Directional MTJ write errors (P→AP vs AP→P) are not worse than symmetric ones at the same rate. What decides it is how many cells flip and in which bit slice. Extra write-verify on the top slices recovers most of the loss.
3. **An 8-bit chip can fly, with a recipe.** A 10% time margin, training with the chip's rounding in the loop, and one calibration per chip against its measured cells. At 0.5% spread, 95–100% of flights arrive without read noise and 79–94% with 0.05% read noise, depending on the training seed (30–32 chips per seed). With a 14-bit DAC and 12-bit ADC this becomes 91–98% and 71–87%.
4. **Temperature needs handling.** A chip 5 °C away from its calibration point gets 0%. A temperature sensor, a per-layer gain fix and one stored calibration per 5 °C band keep 91–99%.
5. **Limits.** One of three training seeds is clearly weaker, two chips were not rescued by calibration, and at 1% cell spread only 44% of flights arrive.

<p align="center">
  <img src="docs/paper/figures/p1-weight-bits.png" width="45%" alt="Median miss vs weight bits">
  <img src="docs/paper/figures/p3-top-slice-protection.png" width="45%" alt="Top-slice write protection">
</p>

*Left: median miss on an ideal chip vs weight precision. Right: protecting the top bit slices against write errors.*

![Three training seeds on the same simulator](docs/paper/figures/seed-comparison.png)

*All three training seeds; each dot is one simulated chip (100 flights). (A) calibration at 0.5% spread vs read noise, (B) 14-bit DAC / 12-bit ADC, (C) temperature bands, (D) the same six chips for each seed.*

## The chip I ended up with

![Proposed MTJ guidance chip](docs/paper/figures/system-diagram.png)

476,672 binary MTJ cells (R_P = 6 kΩ, TMR 150%), 8-bit weights on differential pairs with 7 bit slices, 14-bit DACs, 12-bit ADCs, a small digital controller, and a calibration loop that runs on the ground and once per 5 °C band. Section VIII of the paper has the full spec with the evidence for each line.

The trained network is also written out as a **resistance map**, with every cell's resistance in ohms for an ideal chip and for a calibrated 0.5%-spread chip. See [`docs/resistance-map/`](docs/resistance-map/README.md). Calibration changed only 1,225 cells (0.26%) to rescue that chip.

## Quick start

You need Python 3.10–3.13. A GPU helps for training but isn't required.

```bash
git clone https://github.com/emtypyie/mtj-gcnet.git
cd mtj-gcnet/code
bash scripts/setup_linux.sh && source .venv/bin/activate        # Linux / WSL2
# Windows: powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
python scripts/check_env.py                                     # packages, GPU, physics self-test
```

Rebuild every statistic and figure in the paper from the result CSVs. This takes seconds and needs no large files:

```bash
cd .. && python code/scripts/30_paper_stats.py
```

Fly the trained network on simulated MTJ chips, and export a chip as a resistance map. Both need `code/runs/big_m110/data_train.npz` (see [Large files](#large-files)):

```bash
python scripts/14_mtj_sweep.py --run big_m110 --model gcnet_m110_hw_w8.pt --margin 0.882939 \
    --weight-bits 8 --adc-bits none --dac-bits none --device-sigma 0 0.005 --chips 3 --n 100 --out my_test
python scripts/45_export_resistances.py --skip-calibrated
```

Run scripts from `code/`. Each one takes `--help`.

| What | Script |
|---|---|
| Whole ideal baseline (data, training, flights, refinement) | `run_baseline.py --run baseline --workers 8 --refine` (`--quick` for a 5-min smoke test) |
| Nominal transfer, expert data, training, flights, refinement | `01_solve_nominal.py` … `05_refine.py` |
| Fly on simulated MTJ chips (TMR, converter bits, spread, temperature) | `14_mtj_sweep.py` |
| Write errors vs a matched symmetric twin, top-slice protection | `16_mtj_errors.py` |
| Time-margin data and chip-aware training | `18_margin_data.py`, `15_hw_refine.py` |
| Per-chip calibration, and across temperature | `27_chip_finetune.py`, `33_calib_temp.py` |
| Resistance map | `45_export_resistances.py` |
| Paper stats, figures, .docx and LaTeX builds | `30_paper_stats.py`, `43_seed_comparison.py`, `31_build_paper_docx.py`, `32_build_paper_latex.py` |

## What's in the repo

```
code/
  gcnet/           the library: dynamics, expert data, network, training, Neural-ODE refinement,
                   closed-loop flights, MTJ crossbar model, write-error model, time margin,
                   chip-aware training, per-chip calibration (config.py has every tunable number)
  scripts/         numbered command-line steps (01-45), setup and env-check scripts
  checkpoints/     trained network weights (.pt), see checkpoints/README.md
  runs/            raw outputs: expert data (.npz), run weights, flight CSVs, MTJ sweep CSVs
  logs/            run logs
  notebooks/       Colab version of the ideal baseline
docs/
  paper/           paper-v1.2.pdf, latex/, draft.md (text source), paper-v1.1.docx, stats.json, figures/
  resistance-map/  the network as MTJ cell resistances (ohms) for two chips
  review/          dated result notes, figures, and artifacts/ (the CSV/JSON results behind every
                   number in the paper, plus per-machine logs)
  literature/      literature maps and background notes, including the parameter reference
```

The runs were spread over three machines: a Windows laptop with an RTX 4050 ("laptop" / "win-4050"), a Linux desktop with no GPU ("jane") and a GitHub Codespace ("codespace"). File names and logs use these names.

## Large files

Two expert training sets are over GitHub's 100 MB limit and are **not in git**:

| File | Size |
|---|---|
| `code/runs/big/data_train.npz` | 564 MB |
| `code/runs/big_m110/data_train.npz` | 511 MB |

You only need them to retrain, re-run chip sweeps or re-run calibration. Regenerate them with `02_generate_data.py` / `18_margin_data.py`, which takes a few hours on 8 CPU cores. Everything else, including all weights and result CSVs, is in the repo.

## Notes

- My nominal transfer time is 5.39 years, while the reference paper (Origer & Izzo, arXiv 2404.16908) reports 4.62 years for the same start state. I checked the constants, dynamics and start state and could not find the cause, so all numbers here use 5.39 years and shouldn't be compared directly with that paper.
- A flight "arrives" if it ends within 300,000 km of the target. The paper explains why I chose that line.
- I did this independently as an undergraduate, without institutional supervision or funding.

## Citing

If you use this, please cite the paper:

> Subhadeep Das, "Closed-Loop Evaluation of Neural Spacecraft Guidance on Non-Ideal MTJ Crossbar Hardware," preprint, Zenodo, 2026. https://doi.org/10.5281/zenodo.25371392

```bibtex
@misc{das2026closedloop,
  author    = {Das, Subhadeep},
  title     = {Closed-Loop Evaluation of Neural Spacecraft Guidance on Non-Ideal {MTJ} Crossbar Hardware},
  year      = {2026},
  publisher = {Zenodo},
  note      = {Preprint},
  doi       = {10.5281/zenodo.25371392},
  url       = {https://doi.org/10.5281/zenodo.25371392}
}
```

Questions and corrections are welcome at me@emtypyie.in.
