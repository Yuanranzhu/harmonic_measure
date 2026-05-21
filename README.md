# Harmonic Measure

Numerical solution of a harmonic-measure Dirichlet problem on the rectangular
tube

```text
2 <= Re z <= 100,   -3/5 <= Im z <= 3.5
```

with boundary values

```text
u = 1 on the left and right sides,
u = 0 on the top and bottom sides.
```

The solver uses a sparse finite-difference discretization of Laplace's equation.

## Files

- `solve_tube_harmonic_measure.py`: standalone Python script.
- `tube_harmonic_measure.ipynb`: notebook version with numerical plots.
- `tube_harmonic_measure.png`: example contour plot.

## Requirements

```bash
pip install numpy scipy matplotlib
```

## Run

```bash
python solve_tube_harmonic_measure.py
```

Use a finer grid with:

```bash
python solve_tube_harmonic_measure.py --nx 801 --ny 161
```
