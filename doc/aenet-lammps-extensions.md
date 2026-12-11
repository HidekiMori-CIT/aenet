# Extensions of this fork: aenet-lammps integration, atomic-energy training, structure weights

This fork of ænet 2.0.5 integrates the changes of the
[aenet-lammps](https://github.com/HidekiMori-CIT/aenet-lammps) patch
(`aenet/aenet_lammps.patch`, written for ænet 2.0.4) and adds
training options.  With the default settings, the programs behave like
ænet 2.0.5: training-set files from `generate.x` and the training
history and networks from `train.x` are bit-identical.

## 1. Selecting the Chebyshev descriptor version

The descriptor version used by pair_style aenet (`v00` … `v03`) can now
also be selected in `generate.x` and `predict.x` with the keyword

    SFB_VERSION <n>

| n  | angular expansion variable       | radial cutoff          | angular cutoff              |
|----|----------------------------------|------------------------|-----------------------------|
| -1 | cos θ on [0, π] (aenet ≤ 2.0.3)  | cosine                 | cosine                      |
| 0  | cos θ on [-1, 1] (**default**)   | cosine                 | cosine                      |
| 1  | (cos θ + 1)/2                    | cosine                 | cosine                      |
| 2  | (cos θ + 1)/2                    | polynomial, h = 3      | polynomial, h = 5           |
| 3  | (cos θ + 1)/2                    | polynomial, h = 3      | y²/(1+y²), y=(R−Rc)/1.25    |

Polynomial cutoff: f_c = 1 + h x^(h+1) − (h+1) x^h, x = R/Rc.

The version is not stored in the training-set or potential files.  Use
the same value in `generate.x`, `predict.x` and LAMMPS
(`pair_style aenet v03 …` corresponds to `SFB_VERSION 3`).  Both
programs print the version they use.

Library users can call `aenet_set_sfb_version(int, int*)` /
`aenet_get_sfb_version()` or set the C global `aenet_sfb_ver` (as
pair_aenet.cpp does) before `aenet_load_potential()`.

The activation functions `swish` (x·sigmoid(x)) and `mish`
(x·tanh(softplus(x))) of the aenet-lammps patch are available in the
`NETWORKS` section of `train.in` (e.g., `10:swish`).

## 2. Building the library for LAMMPS

No patch is required anymore.  Following the aenet-lammps README, clone
this repository to `<lammps>/lib/aenet/aenet` and run

    cd <lammps>/lib/aenet/aenet/src
    make -f makefiles/Makefile.gfortran_serial lammps

This creates `<lammps>/lib/aenet/libaenet.a` (built from
position-independent objects, so that shared LAMMPS builds work as
well) and `<lammps>/lib/aenet/Makefile.lammps`.  The target directory
can be changed with `LAMMPS_LIBDIR=<dir>`, the extra link libraries with
`LAMMPS_SYSLIB=...` (the Intel makefiles use `-lifcore`).  Use a serial
makefile for LAMMPS.

With CMake:

    cmake -S . -B build -DBUILD_AENET=ON -DAENET_LAMMPS_LIBDIR=<lammps>/lib/aenet
    cmake --build build --target lammps

Then copy `USER-AENET` of aenet-lammps to `<lammps>/src` and build LAMMPS
with `make yes-user-aenet` as described there.

## 3. Training on atomic energies

`train.x` can fit atomic energies directly instead of (or in addition to)
total energies.

**Data.**  For a structure that is trained on atomic energies, the
first force component of each atom in the XSF file holds the atomic
energy E_i in eV, *including* the free-atom energy of its species
(the same reference as the total energy in the file header).  The second
force component can hold a per-atom weight a_i (used only with
`ATOMIC_ENERGY_WEIGHTS`), the third is ignored:

    # total energy = -79.2160 eV
    ...
    PRIMCOORD
    16 1
    Fe  0.1967 -0.0137 0.2979   -4.9508  1.0  0.0
    ...

The total energy should be the sum of the atomic energies.  It is still
used for the energy normalization, for `MAXENERGY`, and in the
`SAVE_ENERGIES` output; `train.x` warns about structures for which the
two differ by more than 1 meV/atom.  This is the format used by the
earlier `aenet_ae_eval` patch.

**Loss.**  With d_i = E_i,ref − E_i,ANN, the contribution of a structure
is ½ Σ_i a_i d_i² / N (`ATOMIC_ENERGY_NORM mean`, default) or
½ Σ_i a_i d_i² (`ATOMIC_ENERGY_NORM sum`, as in the original patch).
Internally a structure passes the residual r = sqrt(Σ a_i d_i²/N) and its
exact derivative to the optimizer, so all training methods (`bfgs`,
`lm`, `ekf`, `online_sd`, `adam`) work with atomic energies and with
mixed data sets.  The MAE/RMSE printed for such structures are RMS
atomic-energy errors (eV/atom).

**Keywords (`train.in`).**

| keyword                      | meaning                                                          |
|------------------------------|------------------------------------------------------------------|
| `ENERGY_TARGET total|atomic` | default target of all structures (default: `total`)             |
| `STRUCTURE_SETTINGS <file>`  | per-structure targets and weights (see below)                   |
| `ATOMIC_ENERGY_NORM mean|sum`| normalization of the atomic-energy loss (default: `mean`)       |
| `ATOMIC_ENERGY_WEIGHTS`      | use the 2nd force component as per-atom weight                  |

## 4. Per-structure targets and weights

`STRUCTURE_SETTINGS <file>` selects, for each structure, the energy
target and the weight w of the structure in the loss (w·½r²).  Each line
of the file holds a pattern and settings:

    # pattern                 settings
    amorphous/*               target=atomic  weight=2.0
    amorphous/a017.xsf        weight=0.5
    *_vacancy.xsf             5.0
    bcc_*.xsf                 total

* Patterns are compared with the path of the structure *as written in
  generate.in* (a leading `./` is ignored).  Patterns containing `/` must
  match the full path, other patterns only the file name.  `*` matches
  any sequence of characters (including `/`), `?` a single character.
* Settings: `target=total|atomic` (or `total`, `atomic`) and
  `weight=<w>` (or a bare number).  Unset fields keep the defaults
  (`ENERGY_TARGET`, weight 1).
* All matching lines are applied in file order; later lines override
  earlier ones.  Rules that match no structure are reported.
* `weight=0` removes a structure from the fit (it still appears in the
  error statistics).  Weights do not enter the printed MAE/RMSE.

`train.x` prints a summary (number of training/test structures per
target, weight range) before training.

## 5. Validation (2026-12-11, gfortran 13.3, OpenMPI 4)

* `generate.x` without `SFB_VERSION` and with `SFB_VERSION 0` writes
  training-set files identical to ænet 2.0.5; `train.x` without the new
  keywords reproduces the training history and network files of 2.0.5
  bit by bit.
* Unit tests: analytic vs. numerical derivatives and smooth cutoff for
  all descriptor versions (`sfbasis:versions`), swish/mish incl. the
  closed-form derivative of the aenet-lammps patch and large |x|
  (`feedforward:activation`), settings parser (`strucset:settings`).
* Toy BCC-Fe data with known atomic energies: atomic-energy training
  reproduces the atomic energies of the training structures to 4.6 meV
  (total-energy training: 89 meV); mixed targets and all optimizers
  converge; `weight=0` removes deliberately corrupted structures from the
  fit; serial and 2-rank MPI runs give identical errors.
* LAMMPS stable_2Aug2023 with aenet-lammps `USER-AENET` linked against
  the library from `make … lammps` (and from the CMake `lammps` target):
  energies and forces agree with `predict.x` (≤ 5×10⁻⁷); the lattice
  relaxations of the aenet-lammps examples `ANN/Fe_v03` (v03, swish) and
  `ANN/Fe` (v01) reproduce the reference logs.
* Atomic-energy test data generated with `ANN/Fe_v03/Fe.10sw-10sw.nn`
  (2053 crystal structures, 50 randomly displaced BCC cells):
  `predict.x` with `SFB_VERSION 3` reproduces all atomic energies to
  5×10⁻⁷ eV (output rounding).  Test-set RMSE of the atomic energies of the
  displaced cells: 143 meV after total-energy training, 16.5 meV with
  `ENERGY_TARGET atomic`, 9.8 meV when only these cells use the atomic
  target with weight 5.

A Japanese version of this manual is in
[aenet-lammps-extensions-ja.html](aenet-lammps-extensions-ja.html).

## 6. Note on file paths in input files

Keyword values are now read verbatim up to the next blank, so paths such
as `STRUCTURE_SETTINGS ../data/settings.dat` or `TRAININGSET ../x/y.train`
work (list-directed input used to truncate them at the first `/`).
Quoted values are still accepted.
