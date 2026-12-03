# Hydraulic_Fracturing
PKN simulator accounting leakoff
# PKN Hydraulic Fracturing Simulator

A Python simulator for a PKN fracture with Carter leak-off, spurt loss and a variable injection rate. The fluid is Newtonian, with no proppant and no tubing friction.

## Requirements

- Python 3
- NumPy
- Matplotlib

```bash
pip install numpy matplotlib
```

## How to run

```bash
python pkn_simulator.py
```

## Inputs

Edit the `INPUT` dictionary at the top of `pkn_simulator.py`. The current values are examples.

| Key | Meaning | Unit | Example |
|---|---|---|---|
| `height` | Zone height | m | 30 |
| `E` | Young's modulus | Pa | 30e9 |
| `nu` | Poisson's ratio | - | 0.25 |
| `sigma_min` | Minimum in-situ stress | Pa | 40e6 |
| `mu` | Fluid viscosity | Pa·s | 0.1 |
| `CL` | Carter leak-off coefficient | m/s^0.5 | 5e-5 |
| `Sp` | Spurt loss per unit area of one face | m | 5e-4 |
| `schedule` | List of (duration, total rate for both wings) | (min, m³/min) | see below |

```python
schedule=[(5, 2.0), (10, 3.2), (15, 4.5), (10, 0.0)]
```

A zero rate means shut-in. The first stage must have a positive rate.

`N_CELLS` (40) and `STEPS_PER_STAGE` (80) control the grid resolution.

## Outputs

- `pkn_results.png`: rate, net pressure, wellbore width, half-length, bottom-hole pressure and fluid efficiency versus time
- `pkn_results.csv`: time history, including the volume balance error
- Console summary of the final values

## Method

Implicit finite volumes on a grid that stretches with the fracture, solved by Newton iteration. Equations and references are given in the comments in the code.

## Verification

30 min at a constant 3.2 m³/min, no spurt loss:

| Case | Quantity | Simulator | Analytical |
|---|---|---|---|
| No leak-off (Nordgren) | Half-length | 349.9 m | 355.5 m |
| No leak-off (Nordgren) | Wellbore width | 7.76 mm | 7.65 mm |
| High leak-off, CL = 3e-3 (Carter limit) | Half-length | 3.99 m | 4.00 m |

## Limitations

- Fracture closure is not modelled. With the example schedule, the run stops at about 37.5 of 40 minutes, during shut-in.
- Late shut-in results depend on grid resolution.
- The full case with moderate leak-off, spurt loss and variable rate has not been compared with an independent solution.

## References

Check these against the original sources before citing them.

1. Perkins, T.K., Kern, L.R. (1961). Widths of Hydraulic Fractures. JPT 13(9), 937-949.
2. Nordgren, R.P. (1972). Propagation of a Vertical Hydraulic Fracture. SPEJ 12(4), 306-314.
3. Howard, G.C., Fast, C.R. (1957). Optimum Fluid Characteristics for Fracture Extension. API Drilling and Production Practice, 261-270.
4. Economides, M.J., Nolte, K.G. (2000). Reservoir Stimulation, 3rd ed. Wiley.
5. Valko, P., Economides, M.J. (1995). Hydraulic Fracture Mechanics. Wiley.
6. Kemp, L.F. (1990). Study of Nordgren's Equation of Hydraulic Fracturing. SPE Production Engineering 5(3), 311-314.
