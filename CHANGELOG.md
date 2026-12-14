# Changelog

## Unreleased (HidekiMori-CIT fork)

### Added

* Chebyshev descriptor versions -1 to 3 from aenet-lammps
  (`SFB_VERSION` keyword of generate.x/predict.x, C API
  `aenet_set_sfb_version`/`aenet_get_sfb_version`, global `aenet_sfb_ver`).
* `swish` and `mish` activation functions (numerically stable).
* `lammps` target (Makefiles and CMake) that installs `libaenet.a` and
  `Makefile.lammps` for pair_style aenet.
* train.x: atomic-energy target (`ENERGY_TARGET`, `ATOMIC_ENERGY_NORM`,
  `ATOMIC_ENERGY_WEIGHTS`) and per-structure targets and weights
  (`STRUCTURE_SETTINGS`).
* train.x: `ATOMIC_ENERGY_FACTORS` (cohesive atomic energy
  E_i = b_i*E_i,ANN with b_i from the 3rd force component); network evaluations are skipped for atoms with
  a_i = 0 or b_i = 0.
* train.x: `TARGET_ONLY` -- energy factors b_i (3rd force component, as
  for `ATOMIC_ENERGY_FACTORS`) for total-energy structures,
  E_coh = sum_i b_i E_i,coh with the error per sum_i b_i, normalization
  with effective per-atom energies, and no network evaluation for
  b_i = 0.  (Changed 2026-12-14: previously the 2nd force component a_i
  was used and the free-atom energies were scaled; identical for
  E_atom = 0.)
* train.x: `PRINT_INTERVAL` and `SAVE_INTERVAL` -- print the errors and
  write the per-epoch network files only every n epochs (the test set is
  evaluated only for printed epochs).

### Fixed

* Wrong declared size of the output array in `ff_eval` (from aenet-lammps).
* Missing module dependencies for position-independent objects in the
  legacy Makefiles (`make lib` from a clean tree).
* Per-atom weights that are 0 in the XSF file were read as ~-1e-13 for
  non-orthogonal cells (lattice-coordinate round trip in generate.x) and
  rejected as negative; |a_i|, |b_i| <= 1e-8 are now treated as 0.
* String keyword values containing `/` (e.g., `../data/file`) were
  truncated by list-directed input in `io_readnext`.

## Version 2.0.0 (2018-04-08)

### Added since v1.0.0

* Chebyshev descriptor for local atomic environments ([N. Artrith,
  A. Urban, and G. Ceder, Phys. Rev. B 96, 2017,
  014112.](http://dx.doi.org/10.1103/PhysRevB.96.014112))

### Changed since v1.0.0

* Implementation is now thread-safe so that calls to the aenet library
  can be parallelized using shared-memory parallelization.

### Fixed since v1.0.0

* Fixed a bug in the neighbor list that could result in crashes for
  periodic structures with atoms exactly on the cell boundaries.
