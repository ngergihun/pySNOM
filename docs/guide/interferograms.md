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

## Spike correction

`SpikeCorrection` removes spikes that appear only in single runs. It compares all runs
at each mirror position and replaces spikes with the median of the runs. Before that,
the runs are scaled to the same level, so slow drifts between them do not hide the
spikes.

It works with an array with the shape `(runs, points)`. Use the complex signal to
correct amplitude and phase together:

```python
import numpy as np
from pySNOM.interferograms import SpikeCorrection

runs = ifg.data["O2A"] * np.exp(1j * ifg.data["O2P"])
runs = runs.reshape(ifg.parameters["Averaging"], -1)

correction = SpikeCorrection(threshold=15)
corrected = correction.transform(runs)
```

To choose the threshold, check that it lies between the scores of the spikes and of all
other values in `correction.score(runs)`.

To correct all harmonics, detect the spikes in one of them and replace the same values
in the others. Change only the values at the spikes, because the unmodulated signal
`O0A` can be negative, and its sign would be lost:

```python
spikes = correction.detect(runs)
mask = spikes.ravel()
for order in range(6):
    amplitude, phase = ifg.data[f"O{order}A"], ifg.data[f"O{order}P"]
    runs = (amplitude * np.exp(1j * phase)).reshape(spikes.shape)
    corrected = correction.transform(runs, spikes).ravel()
    ifg.data[f"O{order}A"] = np.where(mask, np.abs(corrected), amplitude)
    ifg.data[f"O{order}P"] = np.where(mask, np.angle(corrected), phase)
```

This example is for a single point.

At least three runs are needed, and the correction is more reliable with more of them.
Valid values can be replaced if the signal was lost in many of the runs, so check
interferograms with many detected spikes. Correct spikes before the baseline.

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
