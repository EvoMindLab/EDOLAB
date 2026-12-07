# Evolutionary Dynamic Optimization Laboratory (EDOLAB)

> A Platform for Research and Education in Evolutionary Dynamic Optimization

**Git repository:** [EvoMindLab/EDOLAB](https://github.com/EvoMindLab/EDOLAB)

**The maintained version of EDOLAB is the Python version in [`PythonVersion/`](PythonVersion/README.md).** The MATLAB
version in [`MATLABVersion/`](MATLABVersion/README.md) (last release `v2.10`, with its Octave port) is legacy and is no
longer upgraded.

## 📰 News

- **[December 2026]** 🗂️ The MATLAB version, including the Octave version, has moved to
  [`MATLABVersion/`](MATLABVersion/README.md). It stays available for reproducing earlier work but is **no longer
  upgraded**; all new development happens in the Python version.
- **[November 2026]** 🐍 **The Python version of EDOLAB is released** in [`PythonVersion/`](PythonVersion/README.md).
  It has all the algorithms, benchmarks and performance indicators of the MATLAB version, and adds:
  - the new benchmark generator [**DynPORTAL**](#dynportal), with ten controllable kinds of change;
  - 9 more published algorithms, 36 in all;
  - **EDOLAB Relay**, a web console in English and Chinese that runs experiments on this computer or on remote SSH
    servers, follows their progress, and draws trend and box plots, statistical analyses and interactive landscapes;
  - batch experiments with parallel runs, results stored as SQLite result bundles, and the Friedman (with Nemenyi),
    Wilcoxon signed-rank and rank-sum tests;
  - installation with `pip` on Python 3.10 or later.
- **[November 2026]** 🏆 EDOLAB is the platform of the **Competition on Dynamic Optimization Problems at the 2027
  IEEE Congress on Evolutionary Computation (IEEE CEC 2027)**, 25–28 July 2027, Edinburgh, UK. Its 24 test problems,
  F1–F12 on GMPB and P1–P12 on DynPORTAL, the competition runner, two example algorithms and a template are in
  [`Competition/CEC2027/`](Competition/CEC2027/README.md).
- **[December 2025]** 🎉 EDOLAB has been published in **ACM Transactions on Mathematical Software** (JCR Q1 -
  CORE/ERA A* Ranked Journal): [Algorithm 1060: EDOLAB, a Platform for Research and Education in Evolutionary Dynamic
  Optimization](https://dl.acm.org/doi/10.1145/3785134), DOI [10.1145/3785134](https://doi.org/10.1145/3785134). Please
  [cite it](#citation) if you use EDOLAB in your research.

## Repository Layout

```
EDOLAB/
├── PythonVersion/          # Python version: maintained (platform, benchmarks, algorithms, Relay)
├── Competition/            # competitions that run on PythonVersion
│   └── CEC2027/            # IEEE CEC 2027 Competition on Dynamic Optimization Problems
├── MATLABVersion/          # MATLAB version v2.10 with its Octave version: legacy, no longer upgraded
└── LICENSE
```

## Python Version

| | Python version | MATLAB version |
|---|---|---|
| Status | **maintained** | legacy, no longer upgraded |
| Benchmark generators | GMPB, MPB, FPs, GDBG, **DynPORTAL** | GMPB, MPB, FPs, GDBG |
| Published algorithms | 36 (the 27 of the MATLAB version and 9 more) | 27 |
| Performance indicators | offline error `E_o`, best error before change `E_bbc` | offline error `E_o`, best error before change `E_bbc` |
| Running experiments | command line, batch task files, parallel runs, Relay web console (local and SSH servers) | GUI Mode, Code Mode |
| Results | SQLite result bundles, read by the command line and Relay | GUI Mode records, Excel files |
| Statistics and plots | Friedman with Nemenyi, Wilcoxon signed-rank and rank-sum; trend and box plots; landscape and nearest-better network views | statistical analysis; trend and box plots |
| Requirements | Python 3.10 or later | MATLAB R2016b+ (GUI Mode: R2020b+), or GNU Octave |

Install it and run an algorithm:

```bash
git clone https://github.com/EvoMindLab/EDOLAB.git
cd EDOLAB/PythonVersion
python -m pip install -e .
python -m cli list
python -m cli run --algorithm mQSO --problem GMPB --runs 31 --problem-param Dimension=5
```

It can also be installed without cloning:

```bash
python -m pip install "git+https://github.com/EvoMindLab/EDOLAB.git#subdirectory=PythonVersion"
```

Start the Relay web console from a conda environment named `EDOLAB` (it opens `http://127.0.0.1:8766`; the interface
follows the browser's language and can be switched between English and Chinese):

```bash
python startup_remote.py
```

See [PythonVersion/README.md](PythonVersion/README.md) for batch experiments, statistical analysis, plots, Relay and
adding algorithms.

## DynPORTAL

DynPORTAL is a dynamic extension of the PORTAL landscape generator and is new in the Python version. Its landscapes are
composed of multiple components, each with its own center, height, per-axis conditioning, basin shape, rotation, and
sequence of nonlinear transformations that add local ruggedness. These properties change over time, so the components
differ not only in position and height but also in shape and difficulty. DynPORTAL has ten controllable kinds of
change: six morphological dynamics for smooth changes and four structural dynamics for abrupt changes. This makes it
a tool for evaluating how well an algorithm adapts to landscapes with heterogeneous and changing basins.

![A 2-dimensional DynPORTAL landscape over six consecutive environments](https://github.com/PengMai1998/EDOLAB-Assets/blob/main/DynPORTAL-Landscape.jpg?raw=true)

*A 2-dimensional landscape generated by DynPORTAL over six consecutive environments. The star marks the global optimum
and the circles mark the other components.*

DynPORTAL is registered as `DPORTAL` and is used like the other benchmarks, with `ComponentNumber` in place of
`PeakNumber`:

```bash
python -m cli run --algorithm mQSO --problem DPORTAL --runs 31 \
  --problem-param ComponentNumber=10 --problem-param Dimension=5 --problem-param ChangeFrequency=5000
python scripts/visualize_problem.py --problem DPORTAL --problem-param Dimension=2 --kind landscape
```

Reference: M. Peng, C. Li, D. Yazdani, M. Shan, D. Yazdani, M. Li, and S. Yang, "DynPORTAL: A highly-configurable
benchmark generator for evolutionary dynamic optimization," in *Proceedings of the Genetic and Evolutionary
Computation Conference Companion*, pp. 105–108, 2026.

## CEC 2027 Competition on Dynamic Optimization Problems

`Competition/CEC2027/` serves the Competition on Dynamic Optimization Problems held at the 2027 IEEE Congress on
Evolutionary Computation (IEEE CEC 2027). It holds the 24 test problems of the competition, F1–F12 (GMPB) and P1–P12
(DynPORTAL), a runner that writes the files of a submission, an integrity check of the test problems, two example
algorithms and a template. It runs on `PythonVersion/`. **The test problems must not be modified.**

```bash
python -m pip install -e PythonVersion
python -m Competition.CEC2027.run --algorithm Example_mQSO --smoke
```

See [Competition/CEC2027/README.md](Competition/CEC2027/README.md).

## MATLAB Version (Legacy)

The MATLAB version (`v2.10`) and its Octave version are in [`MATLABVersion/`](MATLABVersion/README.md). They are kept
so that earlier work can be reproduced, but **they are no longer upgraded**: new algorithms, benchmarks and features
are added only to the Python version. Its README describes GUI Mode, Code Mode, the Octave version and how to extend
it; the user manual is `MATLABVersion/User Manual.pdf`.

```matlab
cd MATLABVersion
run GUIMode.m     % or: run CodeMode.m
```

## Citation

If you use EDOLAB in your research, please cite:

[M. Peng, D. Yazdani, D. Yazdani, Z. She, W. Luo, C. Li, J. Branke, T. T. Nguyen, A. H. Gandomi, S. Yang, Y. Jin, and
X. Yao, "Algorithm 1060: EDOLAB, a Platform for Research and Education in Evolutionary Dynamic Optimization," *ACM
Transactions on Mathematical Software*, 2025.](https://dl.acm.org/doi/10.1145/3785134)

```bibtex
@article{mai2026EDOLAB,
author = {Peng, Mai and Yazdani, Delaram and Yazdani, Danial and She, Zeneng and Luo, Wenjian and Li, Changhe and Branke, Juergen and Nguyen, Trung Thanh and Gandomi, Amir H. and Yang, Shengxiang and Jin, Yaochu and Yao, Xin},
title = {Algorithm 1060: EDOLAB, a Platform for Research and Education in Evolutionary Dynamic Optimization},
journal = {ACM Transactions on Mathematical Software},
publisher = {Association for Computing Machinery},
url = {https://doi.org/10.1145/3785134},
doi = {10.1145/3785134},
articleno = {4},
year = {2026},
volume = {52},
number = {1},
pages={1--30}
}
```

## For More Information

For more information about EDOLAB, please refer to the [paper](https://dl.acm.org/doi/10.1145/3785134). If you need
further assistance, please contact Mai Peng at [pengmai1998@gmail.com](mailto:pengmai1998@gmail.com) or Danial Yazdani
at [danial.yazdani@gmail.com](mailto:danial.yazdani@gmail.com).

## License

This program is to be used under the terms of the [GNU](http://www.gnu.org/copyleft/gpl.html) General Public License

Copyright (c) 2022-present **Danial Yazdani**
