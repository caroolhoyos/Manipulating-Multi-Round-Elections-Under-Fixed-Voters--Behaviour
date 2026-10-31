# Hardness of the ad hoc design of multi-round electoral systems to obtain a desired outcome


**Authors:** Carolina Hoyos-Agudo — <cahoyos@ucm.es>, Ismael Rodríguez <isrodrig@ucm.es>, Fernando Rubio <rubiod@ucm.es>

## Project structure

```text
CODE/
│
├── genetic_algorithms/
│   ├── genetic_algorithm.py                    # Base version
│   ├── genetic_algorithm_early_stop.py         # Stops after winning before the round limit
│   └── genetic_algorithm_plots.py              # Plotting utilities
│
├── impartial_culture/                          # Synthetic profiles: Impartial Culture model
│   ├── impartial_culture_experiment_1.py
│   ├── impartial_culture_experiment_2.py
│   ├── impartial_culture_heatmap.py
│   └── results/
│
├── mallows/                                    # Synthetic profiles: Mallows model
│   ├── mallows_experiment_1.py
│   └── results/
│
├── andalusia_regional_elections/               # Real CIS data: 2026 Andalusia regional election
│   ├── andalusia_election_experiment_1.py
│   ├── andalusia_election_experiment_3.py
│   └── results_*/
│
├── general_elections/                          # Real CIS data: 2023 general election
│   ├── general_election_experiment_1.py
│   ├── general_election_experiment_2.py
│   ├── general_election_experiment_all_parties_early_stop.py
│   └── results_*/
│
├── andalusia_election_data_2026/               # CIS study 3558
│   └── MD3558/
│
└── general_election_data_2023/                 # CIS study 3411
    └── 3411_csv/
```

## Data

The real-data experiments use data from the **Spanish Centre for Sociological Research (CIS)**. These data cannot be redistributed and must be requested directly from the CIS. To reproduce the experiments, download the following studies and place them at the expected paths:

| Experiment | CIS study | Question | Expected path |
|---|---|---|---|
| 2026 Andalusia regional election | [Pre-election study 3558](https://www.cis.es/es/estudios/preelectoral-elecciones-autonomicas-2026-comunidad-autonoma-de-andalucia) | P8 | `andalusia_election_data_2026/MD3558/3558_num.csv` |
| 2023 general election | [Pre-election study 3411](https://www.cis.es/es/estudios/preelectoral-elecciones-generales-2023) | P7 | `general_election_data_2023/3411_csv/3411_num.csv` |

The original CSV contents, including their field names and data values, are intentionally preserved in their source language. Code identifiers, documentation, generated-output schemas, and project paths use English.

## Output

Each run writes its detailed results, aggregate results, and related plots to the corresponding `results_*/` directory.

## License

Distributed under the **MIT License**. See `LICENSE`.
