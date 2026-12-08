# Competitions

Competitions that run on the Python version of EDOLAB (`../PythonVersion/`). Each competition has its own folder with
its test problems, its runner and its rules.

| Folder | Competition |
|---|---|
| [`CEC2027/`](CEC2027/README.md) | Competition on Dynamic Optimization Problems at the 2027 IEEE Congress on Evolutionary Computation (IEEE CEC 2027): 24 test problems, F1–F12 on GMPB and P1–P12 on DynPORTAL |

The commands of a competition are run from the root of the EDOLAB repository, for example

```bash
python -m pip install -e PythonVersion
python -m Competition.CEC2027.run --algorithm Example_mQSO --smoke
```
