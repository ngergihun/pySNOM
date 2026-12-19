"""Classes and helpers for processing nanoFTIR interferogram data.

This module provides :class:`NeaInterferogram`, a container for raw
interferogram channels and their acquisition parameters, transformations for
interpolation, baseline and spike correction, and Fourier processing, and
:class:`Tools` utilities for reshaping data and analysing measurement steps.
"""

import numpy as np
import copy
import warnings
from enum import Enum
from functools import lru_cache
from typing import NamedTuple
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal
from scipy.fft import fft, fftshift
from scipy.interpolate import CubicSpline, interp1d
from scipy.ndimage import median_filter
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
from pySNOM.spectra import NeaSpectrum, SingleChannelSpectrum
import re

MeasurementModes = Enum("MeasurementModes", ["None", "nanoFTIR"])
DataTypes = Enum("DataTypes", ["Amplitude", "Phase", "Topography"])
ChannelTypes = Enum("ChannelTypes", ["None", "Optical", "Mechanical"])
ScanTypes = Enum("ScanTypes", ["Point", "LineScan", "HyperScan"])


# INTERFEROGRAMS ------------------------------------------------------------------------------------------------------------------
class NeaInterferogram(NeaSpectrum):
    """Container for raw nanoFTIR interferograms and acquisition parameters.

    Parameters
    ----------
    data : dict
        Dictionary mapping channel names to raw interferogram arrays. For
        line scans and hyperscans, arrays are reshaped to
        ``(PixelArea[0], PixelArea[1], PixelArea[2] * Averaging)``.
    parameters : dict
        Measurement parameter dictionary containing at least ``"PixelArea"``
        and ``"Averaging"`` entries.
    scantype : str, optional
        Name of a :data:`ScanTypes` member used when parameters do not resolve
        the scan geometry.
    filename : str, optional
        Full path, including name, of the source file.
    mode : str, optional
        Name of a :data:`MeasurementModes` member used when parameters do not
        resolve the measurement mode.

    Attributes
    ----------
    data : dict
        Reshaped interferogram channels.
    filename : str or None
        Source file path.
    mode : str
        Resolved measurement mode name.
    scantype : str
        Resolved scan geometry name.
    parameters : dict
        Measurement parameter dictionary.
    """

    def __init__(
        self, data, parameters, scantype="Point", filename=None, mode="nanoFTIR"
    ):
        super().__init__(
            data, parameters, scantype=scantype, filename=filename, mode=mode
        )
        self.data = data

    @property
    def data(self):
        """Dictionary containing the measurement channels."""
        return self._data

    @data.setter
    def data(self, value):
        """Data setter to reshape properly"""
        self._data = Tools.reshape_ifg_data(value, self._parameters)

    def add_channel(self, values, channelname):
        """Add a channel and reshape it to the interferogram layout.

        Parameters
        ----------
        values : array_like
            Flat channel values with a length matching the measurement
            dimensions.
        channelname : str
            Name under which to store the channel.

        Raises
        ------
        ValueError
            If `channelname` already exists in :attr:`data`.
        """
        if channelname not in list(self._data.keys()):
            self._data[channelname] = np.reshape(
                values,
                (
                    int(self.parameters["PixelArea"][0]),
                    int(self.parameters["PixelArea"][1]),
                    int(self.parameters["PixelArea"][2] * self.parameters["Averaging"]),
                ),
            )
        else:
            raise ValueError


# TRANSFORMATIONS ------------------------------------------------------------------------------------------------------------------
class Transformation:
    """Base class for interferogram transformations."""

    def transform(self, data):
        """Transform interferogram data.

        Parameters
        ----------
        data : array_like
            Interferogram data to transform.

        Raises
        ------
        NotImplementedError
            Always, unless overridden by a subclass.
        """
        raise NotImplementedError()


class ProcessInterferogram(Transformation):
    """Fourier transform one interpolated interferogram.

    Parameters
    ----------
    apod : bool, optional
        Apply an asymmetric apodization window before the Fourier transform.
    windowtype : str, optional
        Name of the window function in ``scipy.signal.windows``.
    nzeros : int, optional
        Zero-filling factor applied to the interferogram length.
    wlpidx : int, optional
        Index of the white-light position. If omitted, use the largest
        absolute interferogram value.
    """

    def __init__(self, apod=True, windowtype="blackmanharris", nzeros=4, wlpidx=None):
        self.apod = apod
        self.nzeros = nzeros
        self.wlpidx = wlpidx
        self.windowtype = windowtype

    def transform(self, ifg, maxis):
        """Calculate the positive-frequency complex spectrum.

        Parameters
        ----------
        ifg : array_like
            One-dimensional, uniformly sampled interferogram.
        maxis : array_like
            Mirror-position axis corresponding to `ifg`, in metres.

        Returns
        -------
        complex ndarray
            Positive-frequency complex spectrum after centering and FFT.
        ndarray
            Wavenumber axis corresponding to the returned spectrum, in
            inverse centimetres.
        """
        # Find the location index of the WLP
        if self.wlpidx is None:
            self.wlpidx = np.argmax(np.abs(ifg))
        # Create apodization window
        if self.apod:
            w = Tools.asymmetric_window(
                npoints=len(ifg), centerindex=self.wlpidx, windowtype=self.windowtype
            )
        else:
            w = np.ones(np.shape(ifg))
        ifg = ifg - np.mean(ifg)
        # Calculate FFT
        complex_spectrum = fftshift(fft(ifg * w, self.nzeros * len(ifg)))
        # Calculate frequency axis
        stepsizes = np.median(np.diff(maxis * 1e6))
        Fs = 1 / np.mean(stepsizes)
        faxis = (Fs / 2) * np.linspace(-1, 1, len(complex_spectrum)) * 10000 / 2
        return (
            complex_spectrum[int(len(faxis) / 2) :],
            faxis[int(len(faxis) / 2) :],
        )


class InterpolateInterferogram(Transformation):
    """Reinterpolate raw interferograms to a uniform mirror-position grid.

    Parameters
    ----------
    method : {"spline", "linear"}, optional
        Interpolation method. ``"spline"`` uses
        :class:`scipy.interpolate.CubicSpline`; ``"linear"`` uses
        :func:`scipy.interpolate.interp1d`.
    """

    def __init__(self, method="spline"):
        self.method = method

    def transform(self, ifg, maxis):
        """Interpolate one or more interferograms.

        Parameters
        ----------
        ifg : ndarray
            One- or two-dimensional interferogram data. Rows in a 2-D array
            represent separate interferograms.
        maxis : ndarray
            Mirror-position axis or axes corresponding to `ifg`.

        Returns
        -------
        tuple of ndarray
            Interpolated interferograms and their uniform mirror-position
            axis. Inputs with unsupported dimensionality are returned
            unchanged.
        """
        # if np.iscomplex(ifg).any():
        newifg = np.zeros(np.shape(ifg)) * complex(1j)
        # else:
        # newifg = np.zeros(np.shape(ifg))

        newmaxis = np.zeros(np.shape(maxis))

        match self.method:
            case "spline":
                interp_object = CubicSpline
            case "linear":
                interp_object = interp1d

        # in case of processing multiple interferograms in a 2d array we have to take the median
        # sometimes the point locations has large jumps at the beginning (neaspec machine artifact)
        startM = np.min(np.nanmedian(maxis, axis=0))
        stopM = np.max(np.nanmedian(maxis, axis=0))

        if ifg.ndim == 1:
            newcoords = np.linspace(startM, stopM, num=len(maxis))
            if np.iscomplex(ifg).any():
                interpR = interp_object(maxis, np.real(ifg))
                interpI = interp_object(maxis, np.imag(ifg))
                newifgR = interpR(newcoords)
                newifgI = interpI(newcoords)
                newifg = newifgR + newifgI * complex(1j)
            else:
                interpifg = interp_object(maxis, ifg)
                newifg = interpifg(newcoords)
            return newifg, newcoords
        elif ifg.ndim == 2:
            newcoords = np.linspace(startM, stopM, num=np.shape(maxis)[1])
            for i in range(np.shape(ifg)[0]):
                if np.iscomplex(ifg[i][:]).any():
                    interpR = interp_object(maxis[i][:], np.real(ifg[i][:]))
                    interpI = interp_object(maxis[i][:], np.imag(ifg[i][:]))
                    newifgR = interpR(newcoords)
                    newifgI = interpI(newcoords)
                    newifg[i][:] = newifgR + newifgI * complex(1j)
                    newmaxis[i][:] = newcoords
                else:
                    interpifg = interp_object(maxis[i][:], ifg[i][:])
                    newifg[i][:] = interpifg(newcoords)
                    newmaxis[i][:] = newcoords
            return newifg, newmaxis
        else:
            return ifg, maxis


class BaselineCorrection(Transformation):
    """Subtract a smooth baseline from raw interferograms.

    The baseline is calculated with a Whittaker smoother, separately for each run
    (repeated scan) of each interferogram. The region around the centerburst does
    not influence it and is bridged with a straight line. The baseline is smoothed
    separately on each side of a jump, so it follows the jumps instead of rounding
    them off.

    Parameters
    ----------
    averaging : int
        Number of runs that are joined in each interferogram, the ``"Averaging"``
        parameter of :class:`NeaInterferogram`. Use 1 for interferograms with a
        single run.
    method : {"independent", "shared"}, optional
        How the centerburst region and jumps are detected if they are not given.
        ``"independent"`` detects them in each run separately, so the runs do not
        influence each other. ``"shared"`` detects them once for each
        interferogram, from the average of its runs. The baselines are calculated
        and subtracted separately for each run in both cases.
    burst_region : tuple of float, optional
        Start and end of the region around the centerburst, in the units of the
        mirror-position axis. If omitted, it is detected as in
        :meth:`Tools.estimate_burst_region`.
    jumps : sequence of float, optional
        Positions of sudden, lasting changes of the signal level. If omitted, they
        are detected as in :meth:`Tools.detect_jumps`. Use an empty sequence if
        there are none.
    smoothness : float, optional
        Larger values give a stiffer baseline.

    Raises
    ------
    ValueError
        If `averaging` is not a positive integer or `method` is not known.
    """

    def __init__(
        self,
        averaging,
        method="independent",
        burst_region=None,
        jumps=None,
        smoothness=1e4,
    ):
        if averaging < 1 or averaging != int(averaging):
            raise ValueError("The number of runs has to be a positive integer.")
        if method not in ("independent", "shared"):
            raise ValueError('The method has to be "independent" or "shared".')
        self.averaging = int(averaging)
        self.method = method
        self.burst_region = burst_region
        self.jumps = jumps
        self.smoothness = smoothness

    def _detect(self, maxis, values):
        """Return the centerburst region and jumps, detected if they are not given."""
        region = self.burst_region
        if region is None:
            region = _estimate_burst_region(maxis, values)
        region = sorted(region)
        jumps = self.jumps
        if jumps is None:
            jumps = _detect_jumps(maxis, values, region)
        return region, jumps

    def _calculate(self, ifg, maxis):
        """Return baselines and their levels at the centerburst."""
        ifg, maxis = _as_matching_arrays(ifg, maxis)
        if ifg.shape[-1] % self.averaging:
            raise ValueError(
                f"Interferograms with {ifg.shape[-1]} points can not be split into "
                f"{self.averaging} runs."
            )

        # separate the runs
        runs_shape = ifg.shape[:-1] + (
            self.averaging,
            ifg.shape[-1] // self.averaging,
        )
        ifg_runs, maxis_runs = ifg.reshape(runs_shape), maxis.reshape(runs_shape)

        baseline = np.full(runs_shape, np.nan)
        level = np.full(runs_shape, np.nan)
        for point in np.ndindex(ifg.shape[:-1]):
            runs = _sorted_runs(ifg_runs[point], maxis_runs[point])
            if self.method == "shared" and runs:
                region, jumps = self._detect(*_on_common_axis(runs))
            for run in runs:
                if self.method == "independent":
                    region, jumps = self._detect(run.maxis, run.values[None])
                values = _smooth_baseline(
                    run.maxis, run.values, region, jumps, self.smoothness
                )
                baseline[point][run.index, run.order] = values
                level[point][run.index] = np.interp(np.mean(region), run.maxis, values)
        return baseline.reshape(ifg.shape), level.reshape(ifg.shape)

    def calculate(self, ifg, maxis):
        """Calculate the baselines without subtracting them.

        Parameters
        ----------
        ifg : array_like
            Real-valued interferograms, see :meth:`transform`.
        maxis : array_like
            Mirror-position axis, see :meth:`transform`.

        Returns
        -------
        ndarray
            Baselines with the same shape as `ifg`.
        """
        baseline, _ = self._calculate(ifg, maxis)
        return baseline

    def transform(self, ifg, maxis):
        """Subtract the baseline from an interferogram.

        Each run of the interferogram keeps the level its baseline has in the
        middle of the centerburst region.

        Parameters
        ----------
        ifg : array_like
            One real-valued interferogram or an array of them with the mirror
            positions along the last axis, for example, a channel of a
            :class:`NeaInterferogram`. The runs of an interferogram follow each
            other. Interferograms do not influence each other.
        maxis : array_like
            Mirror-position axis, either common to all interferograms or with the
            same shape as `ifg`.

        Returns
        -------
        ndarray
            Corrected interferograms with the same shape as `ifg`.

        Raises
        ------
        ValueError
            If the data is complex, the shapes do not match, the interferograms can
            not be split into runs or there are too few points for a baseline.
        """
        baseline, level = self._calculate(ifg, maxis)
        return np.subtract(_as_real_array(ifg), baseline) + level


class SpikeCorrection(Transformation):
    """Replace spikes in single runs with the median of all runs.

    Runs (repeated scans) of the same point are compared at each mirror position:

    1. Each run is divided by its level, the median of its absolute values, so that
       slow drifts between runs do not hide spikes.
    2. The deviation of each run from the median of all runs is calculated. If the
       interferograms are complex, it includes changes of the phase.
    3. The score is the deviation divided by the typical deviation at that mirror
       position, and by the noise of the run if it is noisier than usual.
    4. Values with a score above the threshold are replaced with the median, scaled
       back to the level of the run.

    The correction needs at least three runs, and is more reliable if there are more
    of them. The median is only correct if most of the runs are valid, so valid values
    can be replaced if the signal was lost in many runs.

    Amplitude and phase are corrected together if they are combined into a complex
    array, ``amplitude * exp(1j * phase)``. The result is also complex: its absolute
    value is the corrected amplitude and its angle is the corrected phase. If only the
    amplitude is given, as a real array, spikes that are mostly changes of the phase
    can be missed, and the phase has to be corrected separately. Real arrays also need
    more runs, at least about 16, because valid values are more often detected as
    spikes.

    Parameters
    ----------
    threshold : float, optional
        Minimal score of a spike. Use :meth:`score` to check that it lies between
        the scores of spikes and of all other values.

    Examples
    --------
    Correct amplitude and phase of the second harmonic of a
    :class:`NeaInterferogram` ``ifg`` measured at a single point:

    >>> runs = ifg.data["O2A"] * np.exp(1j * ifg.data["O2P"])
    >>> runs = runs.reshape(ifg.parameters["Averaging"], -1)  # (runs, points)
    >>> correction = SpikeCorrection(threshold=15)
    >>> corrected = correction.transform(runs)
    >>> ifg.data["O2A"] = np.abs(corrected).ravel()
    >>> ifg.data["O2P"] = np.angle(corrected).ravel()

    Replace the same values in another harmonic:

    >>> spikes = correction.detect(runs)
    >>> runs = ifg.data["O3A"] * np.exp(1j * ifg.data["O3P"])
    >>> corrected = correction.transform(runs.reshape(spikes.shape), spikes)
    """

    def __init__(self, threshold=15):
        self.threshold = threshold

    @staticmethod
    def _leveled_runs(ifg):
        """Return runs divided by their levels, the median of the runs, and the
        levels."""
        if ifg.ndim < 2:
            raise ValueError("The array has to have the shape (runs, points).")
        if ifg.shape[-2] < 3:
            raise ValueError("At least three runs are needed to correct spikes.")
        level = _nanmedian(np.abs(ifg), axis=-1)
        level[level == 0] = 1  # runs without any signal
        runs = ifg / level
        median = _nanmedian(runs.real, axis=-2)
        if np.iscomplexobj(runs):
            median = median + 1j * _nanmedian(runs.imag, axis=-2)
        return runs, median, level

    def score(self, ifg):
        """Calculate how much the values deviate from the median of all runs.

        Parameters
        ----------
        ifg : array_like
            Runs of an interferogram, see :meth:`transform`.

        Returns
        -------
        ndarray
            Scores with the same shape as `ifg`. Typical values are around 1.

        Raises
        ------
        ValueError
            If `ifg` is not an array of at least three runs.

        Notes
        -----
        The score of each value is calculated in these steps:

        1. ``leveled = ifg / level``, where the level of a run is the median of its
           absolute values. This removes differences of the signal level between runs.
        2. ``distance = abs(leveled - median)``, where the median is taken over all
           runs at the same mirror position, separately for real and imaginary parts.
        3. ``score = distance / typical``, where the typical distance is the median of
           distances of all runs at the same mirror position. A score of 15 means that
           the value is 15 times further from the median than is usual there, so larger
           differences are allowed where all runs differ, for example, next to the
           centerburst.
        4. ``score = score / max(noise, 1)``, where the noise of a run is the median of
           its scores. This lowers the scores of runs that are noisier than usual, but
           does not increase the scores of others.
        """
        runs, median, _ = self._leveled_runs(np.asarray(ifg))
        distance = np.abs(runs - median)
        with np.errstate(divide="ignore", invalid="ignore"):  # if runs are the same
            score = distance / _nanmedian(distance, axis=-2)
            # runs noisier than usual
            return score / np.maximum(_nanmedian(score, axis=-1), 1)

    def detect(self, ifg):
        """Detect spikes without replacing them.

        A value is a spike if its score, see :meth:`score`, is above the threshold.

        Parameters
        ----------
        ifg : array_like
            Runs of an interferogram, see :meth:`transform`.

        Returns
        -------
        ndarray of bool
            Mask with the same shape as `ifg`, true at spikes.

        Raises
        ------
        ValueError
            If `ifg` is not an array of at least three runs.
        """
        return self.score(ifg) > self.threshold

    def transform(self, ifg, spikes=None):
        """Replace spikes in the runs of an interferogram.

        Parameters
        ----------
        ifg : array_like
            Real or complex array with the shape ``(runs, points)``. The runs have to
            be measured at the same mirror positions. If there are additional axes
            before these two, for example, for points of a map, each interferogram is
            processed independently.
        spikes : array_like of bool, optional
            Mask with the same shape as `ifg`, true at the values to replace. If
            omitted, spikes are detected in `ifg`. Use it to replace spikes that were
            detected in another harmonic with :meth:`detect`.

        Returns
        -------
        ndarray
            Corrected runs with the same shape as `ifg`.

        Raises
        ------
        ValueError
            If `ifg` is not an array of at least three runs or the shape of `spikes`
            is different.
        """
        ifg = np.asarray(ifg)
        if spikes is None:
            spikes = self.detect(ifg)
        spikes = np.asarray(spikes, dtype=bool)
        if spikes.shape != ifg.shape:
            raise ValueError("Shapes of interferograms and spikes differ.")
        _, median, level = self._leveled_runs(ifg)
        return np.where(spikes, median * level, ifg)


class ProcessSingleChannel(Transformation):
    """Process one optical demodulation channel into a spectrum.

    Parameters
    ----------
    order : int
        Optical demodulation order. Channels ``O{order}A`` and ``O{order}P``
        are read from the interferogram.
    method : {"abs", "real", "imag", "complex", "simple"}, optional
        Representation used to combine amplitude and phase channels.
    apod : bool, optional
        Apply asymmetric apodization before the Fourier transform.
    windowtype : str, optional
        Name of the SciPy window function used for apodization.
    nzeros : int, optional
        Zero-filling factor for the Fourier transform.
    interpmethod : {"spline", "linear"}, optional
        Method used to make the mirror-position grid uniform.
    simpleoutput : bool, optional
        If true, return arrays instead of a :class:`NeaSpectrum`.
    """

    def __init__(
        self,
        order,
        method="complex",
        apod=True,
        windowtype="blackmanharris",
        nzeros=4,
        interpmethod="spline",
        simpleoutput=False,
    ):
        self.order = order
        self.method = method
        self.windowtype = windowtype
        self.apod = apod
        self.nzeros = nzeros
        self.interpmethod = interpmethod
        self.simpleoutput = simpleoutput

    def transform(self, neaifg):  # Load amplitude and phase of the given channel
        """Process the selected channel of `neaifg`.

        Parameters
        ----------
        neaifg : NeaInterferogram
            Interferogram containing amplitude, phase, and mirror-position
            channels for the requested order.

        Returns
        -------
        tuple of ndarray or NeaSpectrum
            If `simpleoutput` is true, return ``(amplitude, phase,
            wavenumber)``. Otherwise return the processed data as a
            :class:`pySNOM.spectra.NeaSpectrum`.
        """
        # Calculate the interferogram to process based on the given method

        channelA = f"O{self.order}A"
        channelP = f"O{self.order}P"

        ifgA = np.reshape(
            neaifg.data[channelA],
            (neaifg.parameters["Averaging"], neaifg.parameters["PixelArea"][2]),
        )
        ifgP = np.reshape(
            neaifg.data[channelP],
            (neaifg.parameters["Averaging"], neaifg.parameters["PixelArea"][2]),
        )
        Maxis = np.reshape(
            neaifg.data["M"],
            (neaifg.parameters["Averaging"], neaifg.parameters["PixelArea"][2]),
        )

        match self.method:
            case "abs":
                IFG = np.abs(ifgA * np.exp(ifgP * complex(1j)))
            case "real":
                IFG = np.real(ifgA * np.exp(ifgP * complex(1j)))
            case "imag":
                IFG = np.imag(ifgA * np.exp(ifgP * complex(1j)))
            case "complex":
                IFG = ifgA * np.exp(ifgP * complex(1j))
            case "simple":
                IFG = ifgA

        #  Interpolate
        IFG, Maxis = InterpolateInterferogram(method=self.interpmethod).transform(
            IFG, Maxis
        )

        # PROCESS IFGs
        # Check if it is multiple interferograms or just a single one
        if len(np.shape(IFG)) == 1:
            complex_spectrum, f = ProcessInterferogram(
                apod=self.apod, windowtype=self.windowtype, nzeros=self.nzeros
            ).transform(IFG, Maxis)
            amp = np.abs(complex_spectrum)
            phi = np.angle(complex_spectrum)
        else:
            # Allocate variables
            spectraAll = complex(1j) * np.zeros(
                (np.shape(IFG)[0], int(self.nzeros * np.shape(IFG)[1] / 2))
            )
            fAll = np.zeros(np.shape(spectraAll))
            # Go trough all
            for i in range(np.shape(IFG)[0]):
                spectraAll[i, :], fAll[i, :] = ProcessInterferogram(
                    apod=self.apod, windowtype=self.windowtype, nzeros=self.nzeros
                ).transform(IFG[i, :], Maxis[i, :])
            # Average the complex spectra
            complex_spectrum = np.mean(spectraAll, axis=0)
            # Extract amplitude and phase from the averaged complex spectrum
            amp = np.abs(complex_spectrum)
            phi = np.angle(complex_spectrum)
            f = np.mean(fAll, axis=0)

        if self.simpleoutput:
            return amp, phi, f
        else:
            spectrum_data = {}
            spectrum_parameters = copy.deepcopy(neaifg.parameters)
            spectrum_parameters["ScanArea"] = [
                neaifg.parameters["ScanArea"][0],
                neaifg.parameters["ScanArea"][1],
                len(amp),
            ]
            spectrum_data[channelA] = amp
            spectrum_data[channelP] = phi
            spectrum_data["Wavenumber"] = f
            spectrum = NeaSpectrum(spectrum_data, spectrum_parameters)

            return spectrum


class ProcessMultiChannels(Transformation):
    """Process optical channels for demodulation orders zero through five.

    Parameters
    ----------
    method : {"abs", "real", "imag", "complex", "simple"}, optional
        Representation used for each amplitude/phase channel pair.
    apod : bool, optional
        Apply asymmetric apodization before each Fourier transform.
    windowtype : str, optional
        Name of the SciPy window function used for apodization.
    nzeros : int, optional
        Zero-filling factor for each Fourier transform.
    interpmethod : {"spline", "linear"}, optional
        Method used to make the mirror-position grid uniform.
    simpleoutput : bool, optional
        Intended to select array output; when false, return a
        :class:`NeaSpectrum`.
    """

    def __init__(
        self,
        method="complex",
        apod=True,
        windowtype="blackmanharris",
        nzeros=4,
        interpmethod="spline",
        simpleoutput=False,
    ):
        self.method = method
        self.apod = apod
        self.windowtype = windowtype
        self.nzeros = nzeros
        self.interpmethod = interpmethod
        self.simpleoutput = simpleoutput

    def transform(self, neaifg):
        """Process all supported optical channels in `neaifg`.

        Parameters
        ----------
        neaifg : NeaInterferogram
            Interferogram containing optical amplitude and phase channels.

        Returns
        -------
        NeaSpectrum
            Spectrum containing amplitude and phase channels and a
            ``"Wavenumber"`` axis.
        """
        spectrum_data = {}
        spectrum_parameters = copy.deepcopy(neaifg.parameters)

        for order in range(6):
            channelA = f"O{order}A"
            channelP = f"O{order}P"

            amp, phi, f = ProcessSingleChannel(
                order,
                method=self.method,
                apod=self.apod,
                windowtype=self.windowtype,
                nzeros=self.nzeros,
                interpmethod=self.interpmethod,
                simpleoutput=True,
            ).transform(neaifg)

            spectrum_data[channelA] = amp
            spectrum_data[channelP] = phi
            spectrum_data["Wavenumber"] = f

        if self.simpleoutput:
            spectrum_data
        else:
            spectrum_parameters["ScanArea"] = [
                neaifg.parameters["ScanArea"][0],
                neaifg.parameters["ScanArea"][1],
                len(amp),
            ]
            spectrum = NeaSpectrum(spectrum_data, spectrum_parameters)
            return spectrum


class ProcessAllPoints(Transformation):
    """Process every spatial point in an interferogram scan.

    Parameters
    ----------
    method : {"abs", "real", "imag", "complex", "simple"}, optional
        Representation used to combine amplitude and phase channels.
    apod : bool, optional
        Apply asymmetric apodization before each Fourier transform.
    windowtype : str, optional
        Name of the SciPy window function used for apodization.
    nzeros : int, optional
        Zero-filling factor for each Fourier transform.
    interpmethod : {"spline", "linear"}, optional
        Method used to make the mirror-position grid uniform.
    """

    def __init__(
        self,
        method="complex",
        apod=True,
        windowtype="blackmanharris",
        nzeros=4,
        interpmethod="spline",
    ):
        self.method = method
        self.apod = apod
        self.windowtype = windowtype
        self.nzeros = nzeros
        self.interpmethod = interpmethod

    def transform(self, neaifg):
        """Process all available optical channels at every scan point.

        Parameters
        ----------
        neaifg : NeaInterferogram
            Point, line-scan, or hyperscan interferogram.

        Returns
        -------
        NeaSpectrum
            Spectrum data with spatial dimensions preserved and processed
            amplitude, phase, and wavenumber channels.
        """
        if (
            neaifg.parameters["PixelArea"][0] == 1
            and neaifg.parameters["PixelArea"][1] == 1
        ):
            spectra = ProcessMultiChannels(
                method=self.method,
                windowtype=self.windowtype,
                nzeros=self.nzeros,
                apod=self.apod,
                interpmethod=self.interpmethod,
                simpleoutput=False,
            ).transform(neaifg)
        else:
            pixel_area = [
                neaifg.parameters["PixelArea"][0],
                neaifg.parameters["PixelArea"][1],
                int(self.nzeros * neaifg.parameters["PixelArea"][2] / 2),
            ]

            ampFullData = np.zeros((pixel_area[0], pixel_area[1], pixel_area[2]))
            phiFullData = np.zeros(np.shape(ampFullData))
            fFullData = np.zeros(np.shape(ampFullData))

            pointifg_data = dict()
            pointifg_params = dict()
            pointifg_params["PixelArea"] = [1, 1, neaifg.parameters["PixelArea"][2]]
            pointifg_params["Scan"] = "Fourier Scan"
            pointifg_params["Averaging"] = neaifg.parameters["Averaging"]

            spectra_params = dict()
            spectra_params["Scan"] = "Fourier Scan"
            spectra_params["PixelArea"] = pixel_area
            spectra = NeaSpectrum({}, spectra_params, scantype=neaifg.scantype)

            allchannels = list(neaifg.data.keys())
            optical_channels = [
                name
                for name in allchannels
                if re.match("O(.?)A", name) or re.match("O(.?)P", name)
            ]
            orders = [int(n) for c in optical_channels for n in re.findall(r"\d", c)]
            orders = np.unique(np.asarray(orders))

            for order in orders:
                channelA = f"O{order}A"
                channelP = f"O{order}P"

                if channelA not in list(neaifg.data.keys()) or channelP not in list(
                    neaifg.data.keys()
                ):
                    print(
                        f"Skipped processing for order: {order}, since A or P is missing!"
                    )
                    continue
                else:
                    for i in range(pixel_area[0]):
                        for k in range(pixel_area[1]):
                            pointifg_data[channelA] = neaifg.data[channelA][i, k, :]
                            pointifg_data[channelP] = neaifg.data[channelP][i, k, :]
                            pointifg_data["M"] = neaifg.data["M"][i, k, :]
                            pointifg = NeaInterferogram(pointifg_data, pointifg_params)
                            (
                                ampFullData[i, k, :],
                                phiFullData[i, k, :],
                                fFullData[i, k, :],
                            ) = ProcessSingleChannel(
                                order,
                                method=self.method,
                                apod=self.apod,
                                windowtype=self.windowtype,
                                nzeros=self.nzeros,
                                interpmethod=self.interpmethod,
                                simpleoutput=True,
                            ).transform(
                                pointifg
                            )

                    spectra.data[channelA] = ampFullData
                    spectra.data[channelP] = phiFullData
                    spectra.data["Wavenumber"] = fFullData

        return spectra


# TOOLS ------------------------------------------------------------------------------------------------------------------
class Tools:
    """Utility methods for interferogram reshaping and analysis."""

    def __init__(self):
        pass

    @staticmethod
    def reshape_ifg_data(data, params):
        """Reshape raw interferogram channels for spatial scans.

        Parameters
        ----------
        data : dict
            Channel names mapped to flat arrays. The dictionary is modified
            in place for multi-point data.
        params : dict
            Measurement parameters containing ``"PixelArea"`` and
            ``"Averaging"``.

        Returns
        -------
        dict
            The input dictionary, with multi-point channels reshaped to
            ``(PixelArea[0], PixelArea[1], PixelArea[2] * Averaging)``.
        """
        if params["PixelArea"][1] != 1 or params["PixelArea"][0] != 1:
            for channel in list(data.keys()):
                data[channel] = np.reshape(
                    data[channel],
                    (
                        int(params["PixelArea"][0]),
                        int(params["PixelArea"][1]),
                        int(params["PixelArea"][2] * params["Averaging"]),
                    ),
                )
            return data
        else:
            return data

    @staticmethod
    def reshape_linescan_interferogram(data, parameters):
        """Reshape line-scan data into spatial points and interferogram depth.

        Parameters
        ----------
        data : array_like
            Raw line-scan values.
        parameters : dict
            Measurement parameters containing ``"PixelArea"``.

        Returns
        -------
        ndarray
            Array with shape ``(PixelArea[0], PixelArea[2])``.
        """
        return np.reshape(
            np.ravel(data), (parameters["PixelArea"][0], parameters["PixelArea"][2])
        )

    @staticmethod
    def asymmetric_window(npoints, centerindex=None, windowtype="blackmanharris"):
        """Construct an asymmetric window centered at a white-light position.

        Parameters
        ----------
        npoints : int
            Number of samples in the output window.
        centerindex : int, optional
            Index of the window center. Defaults to the midpoint.
        windowtype : str, optional
            Name of a window function in ``scipy.signal.windows``.

        Returns
        -------
        ndarray
            Window with `npoints` samples.
        """
        if centerindex is None:
            centerindex = int(len(windowPart2) / 2)

        # Calculate the length of the two sides
        length1 = (centerindex) * 2
        length2 = (npoints - centerindex) * 2

        # Generate the two parts of the window

        windowfunc = getattr(signal.windows, windowtype)
        windowPart1 = windowfunc(length1)
        windowPart2 = windowfunc(length2)

        # Construct the asymetric window from the two sides
        asymWindow1 = windowPart1[0 : int(len(windowPart1) / 2)]
        if npoints % 2 == 0:
            asymWindow2 = windowPart2[int(len(windowPart2) / 2) : int(len(windowPart2))]
        else:
            asymWindow2 = windowPart2[int(len(windowPart2) / 2) : int(len(windowPart2))]

        return np.concatenate((asymWindow1, asymWindow2))

    @staticmethod
    def analyse_steps(maxis):
        """Calculate mean step sizes and their spread for mirror positions.

        Parameters
        ----------
        maxis : ndarray
            Two-dimensional array whose rows contain mirror-position axes.

        Returns
        -------
        tuple of ndarray
            Mean step sizes and standard deviations of the step sizes, each
            with shape ``(number_of_rows, 1)``.
        """
        stepsize = np.zeros((np.shape(maxis)[0], 1))
        stepspread = np.zeros((np.shape(maxis)[0], 1))
        for i in range(np.shape(maxis)[0]):
            stepsize[i] = np.mean(np.diff(maxis[i, :]))
            stepspread[i] = np.std(np.diff(maxis[i, :]))

        return stepsize, stepspread

    @staticmethod
    def estimate_burst_region(ifg, maxis):
        """Estimate the region around the centerburst.

        The centerburst is the largest deviation of the average interferogram
        from its median. The region extends for 1/16 of the mirror-position range to
        each side, or over the end of the axis if only a few points would be left
        there.

        Parameters
        ----------
        ifg : array_like
            Real-valued interferograms with the mirror positions along the last
            axis.
        maxis : array_like
            Mirror-position axis, either common to all interferograms or with the
            same shape as `ifg`.

        Returns
        -------
        tuple of float
            Start and end of the region.

        Raises
        ------
        ValueError
            If there are no valid values.
        """
        runs = _sorted_runs(*_as_matching_arrays(ifg, maxis))
        if not runs:
            raise ValueError("The interferograms do not contain any values.")
        return _estimate_burst_region(*_on_common_axis(runs))

    @staticmethod
    def detect_jumps(ifg, maxis, burst_region=None):
        """Detect sudden, lasting changes of the signal level.

        Only the changes common to the interferograms are detected, and short
        losses of the signal are ignored. Joined runs have to be separated along
        another axis. Jumps that are closer than about 15 points to the centerburst
        region, to the ends of the axis or to a larger jump can not be detected.

        Parameters
        ----------
        ifg : array_like
            Real-valued interferograms with the mirror positions along the last
            axis.
        maxis : array_like
            Mirror-position axis, either common to all interferograms or with the
            same shape as `ifg`.
        burst_region : tuple of float, optional
            Start and end of the region around the centerburst, which is ignored.
            If omitted, it is estimated.

        Returns
        -------
        list of float
            Sorted positions, in the middle between the neighbouring points.
        """
        runs = _sorted_runs(*_as_matching_arrays(ifg, maxis))
        if not runs:
            return []
        maxis, values = _on_common_axis(runs)
        if burst_region is None:
            burst_region = _estimate_burst_region(maxis, values)
        return _detect_jumps(maxis, values, sorted(burst_region))


# HELPERS FOR SPIKES ------------------------------------------------------------------------------------------------------------------


def _nanmedian(values, axis):
    """Median that keeps the axis. It is NaN, without a warning, if there are no valid
    values."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmedian(values, axis=axis, keepdims=True)


# HELPERS FOR BASELINES ------------------------------------------------------------------------------------------------------------------

# Second differences need at least this many points
MIN_PART_POINTS = 3

# Jump detection, sizes are in points
JUMP_WINDOW = 15  # length of the line fitted on each side of a possible jump
JUMP_GAP = 3  # a jump still has to be there if this many points are skipped
JUMP_MEDIAN = 5  # size of the median filter that removes short losses of the signal
JUMP_THRESHOLD = 5  # minimal size of a jump relative to the noise


def _as_real_array(ifg):
    if np.iscomplexobj(ifg):
        raise ValueError("Complex interferograms are not supported.")
    return np.asarray(ifg, dtype=float)


def _as_matching_arrays(ifg, maxis):
    """Return arrays with the same shape."""
    ifg = _as_real_array(ifg)
    maxis = np.asarray(maxis, dtype=float)
    if maxis.shape not in (ifg.shape, ifg.shape[-1:]):
        raise ValueError("Shapes of interferograms and mirror positions differ.")
    return ifg, np.broadcast_to(maxis, ifg.shape)


class _Run(NamedTuple):
    """Single scan with sorted mirror positions and without unknown values."""

    index: int  # of the row
    order: np.ndarray  # indices that sort the original points
    maxis: np.ndarray
    values: np.ndarray


def _sorted_runs(ifg, maxis):
    """Prepare scans, which are along the last axis. Interpolate unknown values. Skip
    scans without any values."""
    npoints = ifg.shape[-1]
    runs = []
    for index, (values, positions) in enumerate(
        zip(ifg.reshape(-1, npoints), maxis.reshape(-1, npoints))
    ):
        order = np.argsort(positions, kind="stable")
        order = order[~np.isnan(positions[order])]
        values, positions = values[order], positions[order]
        nans = np.isnan(values)
        if nans.all():
            continue
        if nans.any():
            values[nans] = np.interp(positions[nans], positions[~nans], values[~nans])
        runs.append(_Run(index, order, positions, values))
    return runs


def _on_common_axis(runs):
    """Return mirror positions of the first run and values of all runs there, in
    rows."""
    maxis = runs[0].maxis
    return maxis, np.array(
        [
            (
                run.values
                if np.array_equal(run.maxis, maxis)
                else np.interp(maxis, run.maxis, run.values)
            )
            for run in runs
        ]
    )


def _estimate_burst_region(maxis, values):
    mean = np.mean(values, axis=0)
    burst = maxis[np.argmax(np.abs(mean - np.median(mean)))]
    halfwidth = (maxis[-1] - maxis[0]) / 16
    start, stop = burst - halfwidth, burst + halfwidth
    if 0 < np.sum(maxis <= start) < MIN_PART_POINTS:
        start = maxis[0] - halfwidth
    if 0 < np.sum(maxis >= stop) < MIN_PART_POINTS:
        stop = maxis[-1] + halfwidth
    return float(start), float(stop)


def _baseline_parts(maxis, region, jumps):
    """Split the axis outside of the region into separately smoothed parts. Return
    a list of masks."""
    start, stop = region
    outside = (maxis <= start) | (maxis >= stop)
    part = np.searchsorted(np.sort(jumps), maxis) + (len(jumps) + 1) * (maxis >= stop)
    return [(part == p) & outside for p in np.unique(part[outside])]


@lru_cache(maxsize=64)  # interferograms of a map mostly need the same ones
def _whittaker_smoother(n, smoothness):
    """Factorized system of a Whittaker smoother for n points."""
    diff2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    return splu((identity(n) + smoothness * diff2.T @ diff2).tocsc())


def _smooth_baseline(maxis, values, region, jumps, smoothness):
    """Calculate the baseline of a single run. If there is no data on one side of the
    region, the baseline is constant there."""
    parts = _baseline_parts(maxis, region, jumps)
    if not parts:
        raise ValueError("There is no data outside of the centerburst region.")
    baseline = np.empty(len(maxis))
    for part in parts:
        npoints = int(np.sum(part))
        if npoints < MIN_PART_POINTS:
            start, stop = maxis[part][[0, -1]]
            raise ValueError(
                f"Too few points for a baseline between {start:g} and {stop:g}. "
                "Check the centerburst region and jumps."
            )
        baseline[part] = _whittaker_smoother(npoints, float(smoothness)).solve(
            values[part]
        )

    inside = (maxis > region[0]) & (maxis < region[1])
    baseline[inside] = np.interp(maxis[inside], maxis[~inside], baseline[~inside])
    return baseline


def _step_heights(maxis, y, gap_left=0, gap_right=0):
    """Height of a step before each point: the difference between lines fitted to
    JUMP_WINDOW points on each side, after skipping the given number of points. It is
    zero where there are not enough points."""
    heights = np.zeros(len(maxis))
    steps = np.arange(JUMP_WINDOW + gap_left, len(maxis) - JUMP_WINDOW - gap_right + 1)
    if not steps.size:
        return heights

    # a line for each window, defined with its center, mean value and slope
    windows = sliding_window_view(maxis, JUMP_WINDOW)
    centers = np.mean(windows, axis=1)
    dx = windows - centers[:, None]
    y_windows = sliding_window_view(y, JUMP_WINDOW)
    means = np.mean(y_windows, axis=1)
    slopes = np.sum(dx * y_windows, axis=1) / np.sum(dx**2, axis=1)

    middles = (maxis[steps - 1] + maxis[steps]) / 2
    left, right = steps - gap_left - JUMP_WINDOW, steps + gap_right
    heights[steps] = (means[right] + slopes[right] * (middles - centers[right])) - (
        means[left] + slopes[left] * (middles - centers[left])
    )
    return heights


def _step_estimates(maxis, y):
    """Different estimates of step heights, in rows. Short signal losses and fringes
    next to the centerburst can look like jumps, but not in all of them."""
    return np.array(
        [
            _step_heights(maxis, y),
            _step_heights(maxis, y, gap_left=JUMP_GAP),
            _step_heights(maxis, y, gap_right=JUMP_GAP),
            _step_heights(maxis, median_filter(y, JUMP_MEDIAN, mode="nearest")),
        ]
    )


def _find_steps(estimates, min_noise):
    """Return indices of the first points after jumps."""

    def noise(heights):
        valid = np.abs(heights[heights != 0])
        return max(1.4826 * np.median(valid), min_noise) if len(valid) else np.inf

    heights, filtered = estimates[0], estimates[-1]
    same_direction = np.abs(np.sum(np.sign(estimates), axis=0)) == len(estimates)
    score = same_direction * np.minimum(
        np.min(np.abs(estimates[:-1]), axis=0) / noise(heights),
        np.abs(filtered) / noise(filtered),
    )

    steps = []
    while np.max(score) > JUMP_THRESHOLD:
        peak = int(np.argmax(score))
        # the estimate without gaps is the most precise about the position
        start = max(peak - JUMP_GAP, 0)
        steps.append(
            start + int(np.argmax(np.abs(heights[start : peak + JUMP_GAP + 1])))
        )
        score[max(peak - JUMP_WINDOW, 0) : peak + JUMP_WINDOW + 1] = 0
    return steps


def _detect_jumps(maxis, values, region):
    values = values[np.ptp(values, axis=1) > 0]
    if not values.size:
        return []

    # Average so that noisy interferograms have smaller influence
    diffs = np.abs(np.diff(values, axis=1))
    noise = np.median(diffs, axis=1)
    weights = 1 / np.where(noise > 0, noise, np.mean(diffs, axis=1)) ** 2
    y = np.dot(weights, values) / np.sum(weights)

    start, stop = region
    parts = [p for p in (maxis <= start, (maxis >= stop) & (maxis > start)) if p.any()]
    if not parts:
        return []
    # Estimate jumps separately on each side of the region, but compare them to
    # common noise, because a jump could dominate the estimates on a short side
    estimates = np.hstack([_step_estimates(maxis[p], y[p]) for p in parts])
    # the limit avoids detecting numerical errors in data without noise
    min_noise = 1e-3 * max(np.ptp(y[p]) for p in parts)
    if min_noise == 0:
        return []
    maxis = np.hstack([maxis[p] for p in parts])
    return sorted(
        float((maxis[i - 1] + maxis[i]) / 2) for i in _find_steps(estimates, min_noise)
    )
