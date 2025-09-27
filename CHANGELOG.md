# Changelog – Boston Housing Analysis

All changes to the project are documented in this file.

## [Unreleased]

- Additional visualizations
- Expanded feature engineering

## [0.1.0] – 2025-09-26

### Added

- Initial project structure with directories:
  - `data/` (input data, contains `.gitkeep`)
  - `speicher_daten/` (outputs, contains `.gitkeep`)
- Class `DataLoadAndPrepare` in the notebook
- `.gitignore` with rules for data, outputs, environments
- `README.md` with usage guide
- `requirements.txt` with minimal dependencies
- `KURZINFO.md` as a concise overview

### Fixed

- Anonymized paths (`data/` and `speicher_daten/` instead of absolute Windows paths)
- Plot warnings with `ax.legend()` in `Class_PlotMedvScatter`
