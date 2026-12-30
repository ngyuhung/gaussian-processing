# Gaussian Processing

Data processing of Gaussian output files, potential energy surface plotting and vibrational mode analysis.

(Part II Chemistry Programming Exercise 2)

## Features
- Data extraction of Gaussian .out files
    - molecular formula
    - atomic coordinates
    - energy
- 2D potential energy surface plotting (vs bond length and bond angle)
- Harmonic vibrational mode fitting and plotting
    - A-B-A bending mode
    - A-B-A symmetric stretch mode

## File structure

```
gaussian-processing/
|
├── data/
|   ├── H2Ooutfiles/
|   |   ├── H2O.r0.70theta70.0.out
|   |   ├── ...
|   |   ├── H2O.r1.90theta160.0.out
|   |   └──...
|   ├── H2Soutfiles/
|   |   ├── H2S.r0.60theta70.0.out
|   |   ├── ...
|   |   ├── H2S.r1.80theta160.0.out
|   |   └──...
|   └── ...
|
├── notebooks/ 
|   └── tasks.ipynb # specified tasks
|
├── src/
|   └── gaussian_processing/ # package
|       ├── __init__.py
|       ├── a2b.py # for triatomic A2B molecules (C2v or Dinfh)
|       └── settings.py # change directory to data folders and constants here
|
├── .gitignore
├── environment.yml
├── pyproject.toml
└── README.md
```

## Initial setup

Create a new folder `./data` with the data folders in the local repository (this is the default behaviour), or reference another directory by changing `DATA` in `./src/gaussian_processing/settings.py`,

```python
DATA = Path(__file__).parent.parent.parent / 'data' # default
```