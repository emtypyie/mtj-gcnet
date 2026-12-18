# mtj-gcnet

Code and data for the paper **"Closed-Loop Evaluation of Neural Spacecraft Guidance on Non-Ideal MTJ Crossbar Hardware"**.

Subhadeep Das (emtypyie) · me@emtypyie.in · https://emtypyie.in · ORCID [0009-0008-8412-6239](https://orcid.org/0009-0008-8412-6239)

This repo has the code, raw data, trained weights, logs and paper draft for my study of what happens when a spacecraft guidance network runs on a simulated magnetic tunnel junction (MTJ) crossbar chip and has to actually fly the transfer. Everything here is simulation. No hardware was built.

## What I found

Earlier work put guidance and control networks (G&CNETs) on simulated analog in-memory hardware but only checked them open-loop, by comparing each thrust command with the optimal one. I flew the whole low-thrust transfer instead, with the 34,307-parameter network's weights stored in a simulated MTJ crossbar (bit-sliced binary cells, finite DAC/ADC resolution, cell-to-cell spread, read noise, temperature drift and directional write errors). A flight counts as arriving if it ends within 300,000 km of the target. Open-loop error does not predict where a single flight ends up (per-flight Spearman between −0.02 and 0.14), even though it does rank whole hardware settings. An ideal 8-bit chip already pushes the median miss from about 101,000 km to 72 million km. For write errors, the number of flipped cells and their bit position matter, and the flip direction does not make things worse. Extra write protection on the top bit slices recovers much of the loss. To make an 8-bit chip fly, I combined a 10% time margin, training with the chip's rounding in the loop, and a one-time calibration of each chip against its measured cells. At 0.5% cell spread, calibrated chips deliver 95–100% of flights without read noise and 79–94% with 0.05% read noise, depending on the training seed. With a 14-bit DAC and 12-bit ADC this becomes 91–98% and 71–87%. Calibrations stored every 5 °C keep 91–99% of flights arriving within ±2.5 °C. It doesn't always work: one of three seeds is weaker, two chips were not rescued, and at 1% spread only 44% of flights arrive. The full write-up is in `docs/paper/draft.md`.

One known difference: my nominal transfer time is 5.39 years, while the reference paper (Origer & Izzo, arXiv 2404.16908) reports 4.62 years for the same start state. I checked this and could not find the cause, so all numbers here use 5.39 years and should not be compared directly with that paper (see `docs/review/2026-12-12-nominal-tof-check.md`).

## Folder layout

```
code/
  gcnet/           the library: dynamics, expert data (BGOE), network, training, Neural-ODE
                   refinement, closed-loop flights, MTJ crossbar model, write-error model,
                   time margin, chip-aware training, per-chip calibration
                   (config.py holds every tunable number)
  scripts/         numbered command-line steps (01 to 44), plus setup and env-check scripts
  checkpoints/     trained network weights (.pt), see checkpoints/README.md
  runs/            raw outputs: expert datasets (.npz), run weights, flight CSVs, MTJ sweep CSVs
  logs/            run logs from the laptop
  notebooks/       Colab version of the ideal baseline
  requirements.txt
docs/
  paper/           draft.md (main text), draft-v0.7.docx, key-notes.md, stats.json, figures/
  review/          dated result notes, figures/, and artifacts/ (the CSV/JSON results that the
                   paper numbers come from, plus per-machine logs in artifacts/logs/)
  literature/      literature maps 01-08 and the background notes on the research gap,
                   error model, study plan and parameter reference (gap-F-reference.md)
  resistance-map/  the network written out as MTJ cell resistances (ohms), see its README
```

The runs were spread over three machines: a Windows laptop with an RTX 4050 ("laptop" / "win-4050"), a Linux desktop with no GPU ("jane") and a GitHub Codespace ("codespace"). File names and logs use these names.

The trained network is also exported as a resistance map, every MTJ cell's resistance in ohms for an ideal chip and a calibrated 0.5%-spread chip: see [`docs/resistance-map/`](docs/resistance-map/README.md).

## How to run

You need Python 3.10–3.13. A GPU helps for training but isn't required. The CUDA toolkit isn't needed, the PyTorch wheel brings its own.

```bash
git clone https://github.com/emtypyie/mtj-gcnet.git
cd mtj-gcnet/code
bash scripts/setup_linux.sh && source .venv/bin/activate        # Linux / WSL2
# Windows: powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
python scripts/check_env.py                                     # packages, GPU, physics self-test
```

Run everything from `code/`. Each script takes `--help`.

| Step | Script | What it does |
|---|---|---|
| Baseline | `run_baseline.py --run quick --quick` | ~5 min smoke test of the whole pipeline |
| | `run_baseline.py --run baseline --workers 8 --refine` | data, training, flights and refinement in one go |
| 1 | `01_solve_nominal.py` | nominal optimal transfer (optional, a solution ships in `gcnet/nominal_solution.json`) |
| 2 | `02_generate_data.py` | expert trajectories, generated backwards from the target |
| 3 | `03_train.py` | behavioural cloning of the 3×128 network |
| 4 | `04_fly.py` | closed-loop flights, miss distance and velocity error |
| 5 | `05_refine.py` | Neural-ODE refinement on the final-state error |
| MTJ | `14_mtj_sweep.py` | fly the network on simulated MTJ chips over a grid of TMR, converter bits, spread, temperature |
| RQ3 | `16_mtj_errors.py` | directional write errors vs a matched symmetric twin, top-slice protection |
| Margin | `18_margin_data.py`, `15_hw_refine.py` | time-margin expert data and chip-aware refinement |
| Calibration | `27_chip_finetune.py`, `33_calib_temp.py` | per-chip calibration, and calibration across temperature |
| Resistances | `45_export_resistances.py` | writes every cell's resistance for an ideal and a calibrated chip to `docs/resistance-map/` |
| Paper | `30_paper_stats.py`, `43_seed_comparison.py`, `31_build_paper_docx.py` | statistics and figures from the CSVs in `docs/review/artifacts/`, and the .docx build (needs pandoc) |

Example, from the script headers:

```bash
python scripts/14_mtj_sweep.py --run big --tmr 0.5 1 1.5 2 --adc-bits 6 8 --chips 5 --n 100 --out rq2_tmr_adc
python scripts/16_mtj_errors.py --run big --wer 1e-6 1e-5 --protect-top-slices 0 1 2 3 \
    --protect-factor 0.0 --twin --chips 100 --n 100 --tol-km 300000 --out rq3_prot
python scripts/27_chip_finetune.py --net runs/big_m110/gcnet_m110_hw_w8.pt --data big_m110 \
    --sigma 0.005 --chips 0 1 2 --out runs/big_m110/mtj_sweep/my_calib.csv
cd .. && python code/scripts/30_paper_stats.py      # rebuilds docs/paper/stats.json and the p*.png figures
```

The paper statistics only read the CSVs already in `docs/review/artifacts/`, so they run in seconds without any simulation.

## Large files

Three expert datasets are bigger than GitHub's normal file limit:

| File | Size |
|---|---|
| `code/runs/big/data_train.npz` | 564 MB |
| `code/runs/big_m110/data_train.npz` | 511 MB |
| `code/runs/baseline/data_train.npz` | 76 MB |

They are stored with Git LFS or attached as release assets (see the Releases page). They can also be regenerated with `02_generate_data.py` / `18_margin_data.py`, which takes a few hours on 8 CPU cores. Everything else, including all weights and result CSVs, is in the repo as normal files.

## Citing

If you use this, please cite the paper (preprint coming) or link this repo. Questions and corrections are welcome at me@emtypyie.in.
