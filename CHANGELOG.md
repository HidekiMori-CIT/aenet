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

### Fixed

* Wrong declared size of the output array in `ff_eval` (from aenet-lammps).
* Missing module dependencies for position-independent objects in the
  legacy Makefiles (`make lib` from a clean tree).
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
