# Interferograms

`pySNOM.interferograms` provides `NeaInterferogram` and a family of
`ProcessSingleChannel`, `ProcessMultiChannels`, and `ProcessAllPoints`
transformations for turning raw interferogram data into spectra, along with
`InterpolateInterferogram` for resampling onto a regular grid.

```python
from pySNOM.readers import NeaSpectralReader
from pySNOM.interferograms import NeaInterferogram

data, params = NeaSpectralReader("interferogram.txt").read()
ifg = NeaInterferogram(data, params)
```

## Baseline correction

`BaselineCorrection` removes slow drifts of the signal level, for example, from
interferograms assembled from images measured at successive mirror positions. The
region around the centerburst does not influence the baseline, and the baseline
follows sudden jumps of the signal level.

Each interferogram can contain multiple runs, so their number has to be given. Each
run gets its own baseline:

```python
from pySNOM.interferograms import BaselineCorrection

correction = BaselineCorrection(ifg.parameters["Averaging"], method="independent")
ifg.data["O2A"] = correction.transform(ifg.data["O2A"], ifg.data["M"])
```

The method defines how the centerburst region and jumps are detected:

- `"independent"` detects them in each run separately, so the runs do not influence
  each other.
- `"shared"` detects them once for each interferogram, from the average of its runs.
  Small jumps are easier to detect if they are at the same position in all runs.

Detected values can be replaced with known ones. Use `jumps=()` if there are no
jumps:

```python
correction = BaselineCorrection(1, burst_region=(674, 774), jumps=[184.7])
```

Jumps that are common to a whole map can be detected more reliably from all its
interferograms. This example is for interferograms with a single run:

```python
from pySNOM.interferograms import Tools

jumps = Tools.detect_jumps(ifg.data["O2A"], ifg.data["M"])
correction = BaselineCorrection(1, jumps=jumps)
```

Use `correction.calculate` with the same arguments to get the baselines.

See the [API reference](../api/interferograms.rst) for the full list of
interferogram processing classes and helpers.
