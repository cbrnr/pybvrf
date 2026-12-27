## [UNRELEASED] · YYYY-MM-DD
### 🌀 Changed
- Point to pybv and MNE-Python for files in the older BrainVision Core Data Format ([#16](https://github.com/cbrnr/pybvrf/pull/16) by [Stefan Appelhoff](https://github.com/sappelhoff))

## [0.2.0] · 2026-11-09
### 🔧 Fixed
- Bump `uv-build` to latest version ([#15](https://github.com/cbrnr/pybvrf/pull/15) by [Clemens Brunner](https://github.com/cbrnr))
- Fix reading recordings with exactly one marker ([#13](https://github.com/cbrnr/pybvrf/pull/13) by [Clemens Brunner](https://github.com/cbrnr))
- Fix reading recordings in which some channels (e.g., EOG) have no coordinates ([#12](https://github.com/cbrnr/pybvrf/pull/12) by [Clemens Brunner](https://github.com/cbrnr))
- Fix spurious MNE fiducial warning when reading recordings with CapTrak coordinates ([#14](https://github.com/cbrnr/pybvrf/pull/14) by [Clemens Brunner](https://github.com/cbrnr))

## [0.1.4] · 2026-04-16
### 🗑️ Removed
- Remove support for Python 3.10 and 3.11 ([#8](https://github.com/cbrnr/pybvrf/pull/8) by [Clemens Brunner](https://github.com/cbrnr))

## [0.1.3] · 2026-04-14
### 🌀 Changed
- Make MNE-Python integration optional (install with `pybvrf[mne]` to use) ([#5](https://github.com/cbrnr/pybvrf/pull/5) by [Clemens Brunner](https://github.com/cbrnr))

## [0.1.2] · 2026-02-26
### 🔧 Fixed
- Bump `uv-build` to latest version ([#4](https://github.com/cbrnr/pybvrf/pull/4) by [Clemens Brunner](https://github.com/cbrnr))

## [0.1.1] · 2026-02-25
### ✨ Added
- Add `__version__` attribute ([#1](https://github.com/cbrnr/pybvrf/pull/1) by by [Clemens Brunner](https://github.com/cbrnr))

### 🔧 Fixed
- Use more robust method for accessing package resources ([#3](https://github.com/cbrnr/pybvrf/pull/3)) by [Clemens Brunner](https://github.com/cbrnr))

## [0.1.0] · 2026-02-17
### ✨ Added
- Initial release 🎉 (by [Clemens Brunner](https://github.com/cbrnr))
