# TdasPop

[![tests](https://github.com/rbiswas4/TdasPop/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/rbiswas4/TdasPop/actions/workflows/tests.yml) [![PyPI version](https://badge.fury.io/py/tdaspop.svg)](https://pypi.org/project/tdaspop/)

TdasPop models populations of astronomical sources whose brightness changes over time. You can describe the properties of individual sources, calculate event rates across redshift bins and draw samples for a simulated survey.

## Installation

Choose one of the following in a fresh Python environment. Both install the package as `tdaspop`.

**From [PyPI](https://pypi.org/project/tdaspop/)**

The 0.2.0 wheel does not declare its runtime dependencies. Install them alongside the package.

```sh
python -m pip install numpy scipy astropy future tdaspop
```

**From source**

Use the checkout for the latest changes, including `GMMSampler`. The requirements file also installs the tools used by the test suite.

```sh
git clone https://github.com/rbiswas4/TdasPop.git
cd TdasPop
python -m pip install -r install/pip-requirements.txt
python -m pip install -e .
```

## Simulate a survey

How many events does the model predict out to redshift 1.2 for a ten-year survey covering five square degrees? This example uses a rate proportional to `1 + z`.

```python
import numpy as np
from tdaspop import PowerLawRates

rates = PowerLawRates(
    rng=np.random.RandomState(1),
    sky_area=5.0,
    survey_duration=10.0,
    zbin_edges=np.linspace(0.0, 1.2, 201),  # 200 redshift bins
    beta_rate=1.0,
)
print(f"Expected events: {rates.z_sample_sizes.sum():.1f}")
print(f"Simulated events: {rates.z_samples.size}")
```

The model predicts about 6,911 events. `z_sample_sizes` gives the expected count in each redshift bin. `z_samples` contains one redshift per event in a random realization, so its length can differ from the expected total.

## Examples

- The [power-law rate notebook](examples/Demo_PowerLawRates.ipynb) checks the sum over redshift bins against the survey volume calculation.
- [A two-source population](examples/Demo_Population.ipynb) shows how to subclass `tdaspop.BasePopulation` and look up parameters by source ID. This notebook also requires `pandas`.
- [SNPop](https://github.com/rbiswas4/SNPop/blob/master/snpop/saltpop.py) uses `tdaspop.BasePopulation` to model Type Ia supernovae. See its [simple SALT population](https://github.com/rbiswas4/SNPop/blob/master/Examples/Demo_SimpleSALTPopulation.ipynb) and [Gaussian mixture](https://github.com/rbiswas4/SNPop/blob/master/Examples/Demo_Gmm.ipynb) notebooks.

## Releasing

Versioning is managed with [bump-my-version](https://github.com/callowayproject/bump-my-version) (`pip install bump-my-version`, or already included in `install/pip-requirements.txt`). To cut a release, bump `tdaspop/version.py` and tag the commit with one command:
```
bump-my-version bump patch   # or minor / major
```
This updates `tdaspop/version.py`, commits the change, and creates a matching `vX.Y.Z` git tag.

## Documentation

API docs are built with [Sphinx](https://www.sphinx-doc.org/) from the docstrings in `tdaspop/` (numpy-style, parsed via `sphinx.ext.napoleon`), configured for [Read the Docs](https://readthedocs.org/) via `.readthedocs.yaml`. To build locally:
```
pip install -r docs/requirements.txt
pip install -e .
sphinx-build -b html docs docs/_build/html
```
then open `docs/_build/html/index.html`. A `docs` GitHub Actions workflow builds the docs (with warnings treated as errors) on every push and PR as a sanity check.

To actually host these on readthedocs.org, the repo needs to be imported there once (Import a Project -> select `rbiswas4/TdasPop`) by an account owner -- that step can't be done from here.

## Code style

Code is formatted with [Black](https://github.com/psf/black), enforced via [pre-commit](https://pre-commit.com/) (`pip install pre-commit`, or already included in `install/pip-requirements.txt`). To enable it locally, run once per clone:
```
pre-commit install
```
This reformats changed files with Black on every commit.


