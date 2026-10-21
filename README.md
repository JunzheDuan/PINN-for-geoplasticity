# PINN for nonlocal geomaterial plasticity

Repository: [https://github.com/JunzheDuan/PINN-for-geoplasticity](https://github.com/JunzheDuan/PINN-for-geoplasticity)

This repository accompanies the manuscript **"A unified unsupervised variational physics-informed neural framework for nonlocal geomaterial elastoplasticity"**.

The implementation solves incremental, quasi-static geomaterial elastoplasticity problems using a variational physics-informed neural network (PINN). Displacement and nonlocal equivalent plastic strain are represented by the neural network, while stress and internal plastic variables are updated by return-mapping algorithms.

## Implemented constitutive models and numerical cases

| Paper case | Case key used by `main.py` | Description | Parameter file |
|---:|---|---|---|
| 1 | `case1` | Drucker--Prager, monotonic loading | `case1.py` |
| 2 | `case2` | Mohr--Coulomb, monotonic loading | `case2.py` |
| 3 | `case3` | Hoek--Brown, monotonic loading | `case3.py` |
| 4 | `case4` | Drucker--Prager strain softening, reference mesh | `case4.py` |
| 5 | `case5` | Drucker--Prager strain softening, finer mesh | `case5.py` |
| 6 | `case6` | Drucker--Prager strain softening, coarser mesh | `case6.py` |
| 7 | `case7` | Loading--unloading--reloading | `case7.py` |
| 8 | `case8` | Load reversal without kinematic hardening | `case8.py` |
| 9 | `case9` | Load reversal with kinematic hardening | `case9.py` |
| 10 | `case10` | Mixed hardening on the first additional geometry | `case10.py` |
| 11 | `case11` | Mixed hardening on the second additional geometry | `case11.py` |

## Repository contents

- `main.py`: incremental PINN training driver.
- `function.py`: neural-network, variational, constitutive-update, and training routines.
- `combnet_initializer.py`: model and case initialization utilities.
- `case1.py`--`case11.py`: material, geometry, loading, neural-network, and optimizer settings indexed exactly as in the manuscript.
- `mesh_plasticity*.nas`: meshes used by Cases 1--11.
- `post_processing.py`: PINN/COMSOL field plotting and energy-history export.
- `compare_with_COMSOL.py`: PINN--FEM field comparison and relative-error evaluation.
- `plotting_style.py`: plotting utilities.
- `COMSOL_results/`: exported FEM reference fields for all numerical cases.
- `COMSOL_model_files/`: COMSOL Multiphysics 6.3 model files used to generate the reference solutions.

Training checkpoints are written to `record/`. This directory is intentionally not version-controlled because its contents can be regenerated.

## Software requirements

The reported calculations were performed with:

- Python 3.12
- TensorFlow 2.20.0
- NumPy 1.26.4
- pandas 2.3.3
- Matplotlib 3.9.2
- meshio 5.3.5
- SciPy 1.14.1
- openpyxl 3.1.5

Install the Python dependencies in a clean virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The PINN calculations do not require COMSOL. COMSOL Multiphysics 6.3 is required only to open or rerun the `.mph` reference models. The exported reference fields in `COMSOL_results/` can be used without COMSOL.

## Running a numerical case

All commands should be executed from the repository root because meshes, checkpoints, and reference data are addressed by relative paths.

Pass one of the manuscript case keys to `main.py`:

```bash
python main.py case1
```

Replace `case1` by any key from `case1` through `case11`. If the argument is omitted, Case 1 is used.

The program trains the selected case sequentially over its prescribed load increments. It creates:

- `record/ckpt_<time>.weights.h5`: neural-network checkpoints;
- `record/eps_p_prev_<time>.tfr`: plastic-strain history;
- `record/kappa_prev_<time>.tfr`: equivalent-plastic-strain history;
- `record/backstress_prev_<time>.tfr`: back-stress history;
- `data_for_post_process`: metadata identifying the trained case.

> **Important:** `record/` and `data_for_post_process` are shared by all cases. Move or rename the generated outputs before starting another case if results from multiple cases must be retained.

## Post-processing

### Plot PINN or COMSOL fields

At the top of `post_processing.py`, select:

- `PLOT_SOURCE`: `"PINN"` or `"COMSOL"`;
- `COMSOL_CASE`: `None` to use the case stored by the training run, or an explicit key from `case1` through `case11`;
- `PLOT_TIMES`: loading instants to plot;
- `PLOT_FIELDS`: requested field variables.

Then run:

```bash
python post_processing.py
```

For PINN results, the script also writes `Energy_hist.xlsx`, containing the mechanical-energy terms, nonlocal energy, top-boundary reaction force, and maximum local/nonlocal plastic strains.

### Compare PINN and FEM solutions

At the top of `compare_with_COMSOL.py`, select a `COMSOL_CASE` key from `case1` through `case11`, together with `COMPARE_TIMES` and `COMPARE_FIELDS`, and then run:

```bash
python compare_with_COMSOL.py
```

The script reports relative L2 errors and plots the absolute error fields. The comparison requires checkpoints from the matching PINN case in `record/`.

## COMSOL reference models

The `.mph` files were generated with COMSOL Multiphysics 6.3. Cases 1, 2, and 4--11 use constitutive functionality configured directly in their COMSOL models. Case 3 is different: its Hoek--Brown constitutive update is connected to COMSOL through the **External Material** interface and loads the supplied Windows dynamic-link library:

```text
COMSOL_model_files/hb_external_material.dll
```

The DLL must remain accessible when `Case3_HB_model.mph` is opened or solved. If COMSOL cannot locate it automatically, select the library manually in the External Material node. The return-mapping procedure implemented by the external material follows the algorithm cited for the Hoek--Brown model in the accompanying manuscript. Users of the COMSOL implementation should cite both the accompanying paper and that original algorithmic reference.

The supplied DLL was written by Junzhe Duan for this project. It is a Windows x86-64 binary associated with COMSOL Multiphysics 6.3 and is distributed under the BSD 3-Clause License together with the original project software. Its source-availability and build status are documented in `COMSOL_model_files/README.md` and `COMSOL_model_files/BUILD.md`.

## Reproducibility notes

- The random seed is fixed to `0` in all parameter files.
- The reported simulations use single-precision TensorFlow calculations.
- CPU and GPU execution may produce small floating-point differences.
- COMSOL solution datasets should be cleared from the `.mph` files before archiving if smaller distributable model files are desired. The independently exported reference fields remain available in `COMSOL_results/`.

## Citation

If you use this code, please cite the software using the metadata in `CITATION.cff`. The archive DOI will be added after the first public release has been deposited in Zenodo. The accompanying paper will be added as the preferred citation when its publication metadata are available.

## Data and code availability

The actively maintained version of the code is available at [https://github.com/JunzheDuan/PINN-for-geoplasticity](https://github.com/JunzheDuan/PINN-for-geoplasticity). A versioned archival DOI will be added here after the first public GitHub release has been archived in Zenodo.

## License

This software, including the supplied external-material implementation, is distributed under the BSD 3-Clause License. See `LICENSE` for details. The license applies to the original software developed for this project; COMSOL Multiphysics itself is proprietary software and is not distributed with this repository.
