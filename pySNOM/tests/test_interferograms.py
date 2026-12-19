import unittest
import os

import numpy as np

import pySNOM
from pySNOM import readers
from pySNOM.interferograms import (
    BaselineCorrection,
    NeaInterferogram,
    ProcessSingleChannel,
    ProcessMultiChannels,
    ProcessAllPoints,
    Tools,
)


class test_Neaspectrum(unittest.TestCase):
    def __init__(self, methodName: str = "runTest") -> None:
        super().__init__(methodName)
        fdata = "datasets/testifg_singlepoint.txt"
        data_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], fdata))
        data, measparams = data_reader.read()
        self.ifg = NeaInterferogram(data, measparams, filename=fdata)

        f = "datasets/testifg_multipoints.txt"
        file_reader = readers.NeaSpectralReader(os.path.join(pySNOM.__path__[0], f))
        data, params = file_reader.read()
        self.multi_ifg = NeaInterferogram(data, params)

    def test_pointinterferogram_object(self):
        np.testing.assert_almost_equal(self.ifg.data["O2A"][100], 9.564073)
        np.testing.assert_string_equal(self.ifg.parameters["Scan"], "Fourier Scan")
        np.testing.assert_string_equal(self.ifg.scantype, "Point")
        np.testing.assert_equal(np.shape(self.ifg.data["O2A"])[0], 2048)

    def test_multipointinterferogram_object(self):
        np.testing.assert_array_equal(
            self.multi_ifg.data["Run"][1, 0], np.asarray([0, 0, 0, 1, 1, 1])
        )

    def test_singlechannel_process(self):
        a2, p2, wn2 = ProcessSingleChannel(order=2, simpleoutput=True).transform(
            self.ifg
        )

        np.testing.assert_almost_equal(a2[500], 62.18682449597315)
        np.testing.assert_almost_equal(p2[500], 2.7921248371008596)
        np.testing.assert_almost_equal(wn2[500], 1276.2183207594132)

    def test_multichannel_process(self):
        s_multichannel = ProcessMultiChannels(apod=True).transform(self.ifg)

        np.testing.assert_almost_equal(
            s_multichannel.data["O3A"][500], 23.374168641358338
        )
        np.testing.assert_almost_equal(
            s_multichannel.data["O3P"][500], -0.9999766071179981
        )
        np.testing.assert_almost_equal(
            s_multichannel.data["Wavenumber"][500], 1276.2183207594132
        )

    def test_fullauto_process(self):
        s_allpoints = ProcessAllPoints().transform(self.ifg)

        np.testing.assert_almost_equal(s_allpoints.data["O3A"][500], 23.374168641358338)
        np.testing.assert_almost_equal(
            s_allpoints.data["O3P"][500], -0.9999766071179981
        )
        np.testing.assert_almost_equal(
            s_allpoints.data["Wavenumber"][500], 1276.2183207594132
        )


BURST = 300
REGION = (250, 350)


class SimulatedMap(unittest.TestCase):
    """Interferograms of 12 scan lines with 10 points. The signal level and fringes
    depend on the point."""

    def setUp(self):
        self.maxis = np.arange(401.0)
        line, column = np.mgrid[:12, :10]
        self.scale = (1 + 0.02 * column + 0.01 * line)[:, :, None]
        self.fringes = (
            4
            * np.exp(-(((self.maxis - BURST) / 8) ** 2))
            * np.cos((self.maxis - BURST) / 2)
        )
        self.baseline = self.scale * (5 + 0.002 * self.maxis)
        self.clean = self.baseline + self.scale * self.fringes
        noise = np.random.RandomState(0).normal(scale=0.02, size=self.clean.shape)
        self.ifg = self.clean + noise
        self.jump = 2.0 * (self.maxis > 100.5)


class TestBaselineCorrection(SimulatedMap):
    def test_transform(self):
        correction = BaselineCorrection(1, burst_region=REGION)
        np.testing.assert_allclose(
            correction.calculate(self.clean, self.maxis), self.baseline, atol=1e-4
        )
        out = correction.transform(self.clean, self.maxis)
        # the level at the centerburst is kept
        expected = self.scale * self.fringes + self.baseline[:, :, [BURST]]
        np.testing.assert_allclose(out, expected, atol=1e-4)

    def test_region_does_not_influence_baseline(self):
        correction = BaselineCorrection(1, burst_region=REGION)
        expected = correction.calculate(self.ifg, self.maxis)
        self.ifg[:, :, 251:350] = 1000
        np.testing.assert_array_equal(
            correction.calculate(self.ifg, self.maxis), expected
        )

    def test_jumps(self):
        ifg = self.clean + self.jump
        expected = self.baseline + self.jump
        for jumps in ([100.5], Tools.detect_jumps(ifg, self.maxis)):
            baseline = BaselineCorrection(
                1, burst_region=REGION, jumps=jumps
            ).calculate(ifg, self.maxis)
            np.testing.assert_allclose(baseline, expected, atol=1e-4)
        for method in ("independent", "shared"):  # detected
            baseline = BaselineCorrection(1, method).calculate(
                self.ifg + self.jump, self.maxis
            )
            np.testing.assert_allclose(baseline, expected, atol=0.1)
        baseline = BaselineCorrection(1, burst_region=REGION, jumps=()).calculate(
            ifg, self.maxis
        )
        self.assertGreater(np.max(np.abs(baseline - expected)), 0.5)

    def test_shapes(self):
        correction = BaselineCorrection(1)
        expected = correction.transform(self.ifg, self.maxis)
        self.assertEqual(expected.shape, self.ifg.shape)
        maxis = np.broadcast_to(self.maxis, self.ifg.shape)
        np.testing.assert_array_equal(correction.transform(self.ifg, maxis), expected)
        flat = self.ifg.reshape(-1, 401)
        np.testing.assert_array_equal(
            correction.transform(flat, self.maxis), expected.reshape(-1, 401)
        )
        self.assertEqual(correction.transform(self.ifg[0, 0], self.maxis).shape, (401,))

    def test_interferograms_are_independent(self):
        # different centerbursts and mirror positions
        ifg = np.array([self.ifg[0, 0], np.roll(self.ifg[0, 1], -100)])
        maxis = np.array([self.maxis, 2 * self.maxis + 5])
        correction = BaselineCorrection(1)
        out = correction.transform(ifg, maxis)
        baseline = correction.calculate(ifg, maxis)
        for i in range(2):
            single = correction.transform(ifg[i], maxis[i])
            self.assertEqual(single.shape, (401,))
            np.testing.assert_array_equal(out[i], single)
            np.testing.assert_array_equal(
                baseline[i], correction.calculate(ifg[i], maxis[i])
            )

    def test_independent_runs(self):
        # runs with different levels, drifts, jumps, centerbursts and mirror positions
        second = np.roll(self.ifg, 60, axis=-1) + 1 + 0.01 * self.maxis + self.jump
        runs = np.stack((self.ifg, second), axis=-2)
        maxis = np.broadcast_to([self.maxis, self.maxis + 0.3], runs.shape)
        expected = BaselineCorrection(1).transform(runs, maxis)

        joined_shape = self.ifg.shape[:2] + (802,)
        joined, joined_maxis = runs.reshape(joined_shape), maxis.reshape(joined_shape)
        correction = BaselineCorrection(2, method="independent")
        out = correction.transform(joined, joined_maxis)
        np.testing.assert_array_equal(out, expected.reshape(joined_shape))
        # a single point and a common axis
        np.testing.assert_array_equal(
            correction.transform(joined[0, 0], joined_maxis[0, 0]), out[0, 0]
        )
        np.testing.assert_array_equal(
            correction.transform(joined, joined_maxis[0, 0]), out
        )

    def test_shared_runs(self):
        # the second run is measured backwards and has a different level and drift
        runs = np.stack((self.ifg[0, 0], self.ifg[0, 1] + 1 + 0.01 * self.maxis)) + [
            self.jump,
            0.02 * self.jump,
        ]
        runs[1] = runs[1, ::-1]
        maxis = np.stack((self.maxis, self.maxis[::-1]))
        # the jump is too small to be detected in the second run
        self.assertEqual(Tools.detect_jumps(runs[0], maxis[0]), [100.5])
        self.assertEqual(Tools.detect_jumps(runs[1], maxis[1]), [])
        self.assertEqual(Tools.detect_jumps(runs, maxis), [100.5])

        # region and jumps are common, but baselines are not
        region = Tools.estimate_burst_region(runs, maxis)
        expected = BaselineCorrection(1, burst_region=region, jumps=[100.5])
        out = BaselineCorrection(2, method="shared").calculate(
            runs.ravel(), maxis.ravel()
        )
        np.testing.assert_array_equal(out, expected.calculate(runs, maxis).ravel())
        independent = BaselineCorrection(2).calculate(runs.ravel(), maxis.ravel())
        np.testing.assert_array_equal(independent[:401], out[:401])
        self.assertGreater(np.max(np.abs(independent[401:] - out[401:])), 0.001)

        # a run without values does not matter
        runs[0] = np.nan
        out = BaselineCorrection(2, method="shared").calculate(
            runs.ravel(), maxis.ravel()
        )
        self.assertTrue(np.all(np.isnan(out[:401])))
        np.testing.assert_array_equal(out[401:], independent[401:])

    def test_invalid_parameters(self):
        with self.assertRaises(TypeError):
            BaselineCorrection()  # the number of runs has to be given
        for averaging in (0, -1, 1.5):
            with self.subTest(averaging), self.assertRaises(ValueError):
                BaselineCorrection(averaging)
        with self.assertRaises(ValueError):
            BaselineCorrection(1, method="unknown")
        with self.assertRaises(ValueError):
            BaselineCorrection(3).transform(self.ifg, self.maxis)

    def test_order_of_positions(self):
        correction = BaselineCorrection(1)
        np.testing.assert_allclose(
            correction.transform(self.ifg[:, :, ::-1], self.maxis[::-1]),
            correction.transform(self.ifg, self.maxis)[:, :, ::-1],
        )

    def test_unknown_values(self):
        self.ifg[0, 0] = np.nan
        self.ifg[0, 1, 10:20] = np.nan
        out = BaselineCorrection(1).transform(self.ifg, self.maxis)
        np.testing.assert_array_equal(np.isnan(out), np.isnan(self.ifg))

    def test_region_to_the_end(self):
        baseline = BaselineCorrection(1, burst_region=(250, 1000)).calculate(
            self.ifg, self.maxis
        )
        np.testing.assert_allclose(baseline[:, :, 250:] - baseline[:, :, [250]], 0)

    def test_invalid(self):
        for kwargs in [
            {"burst_region": (-1, 1000)},
            {"burst_region": (250, 399)},
            {"burst_region": REGION, "jumps": [1]},
        ]:
            with self.subTest(kwargs), self.assertRaises(ValueError):
                BaselineCorrection(1, **kwargs).transform(self.ifg, self.maxis)
        with self.assertRaises(ValueError):
            BaselineCorrection(1).transform(self.ifg * 1j, self.maxis)
        with self.assertRaises(ValueError):
            BaselineCorrection(1).transform(self.ifg, self.maxis[:-1])

    def test_measured(self):
        fdata = os.path.join(pySNOM.__path__[0], "datasets/testifg_singlepoint.txt")
        ifg = NeaInterferogram(*readers.NeaSpectralReader(fdata).read())
        self.assertEqual(ifg.parameters["Averaging"], 2)
        channel, maxis = ifg.data["O2A"], ifg.data["M"]
        single = BaselineCorrection(1)
        out = BaselineCorrection(ifg.parameters["Averaging"]).transform(channel, maxis)
        self.assertEqual(out.shape, channel.shape)
        for run in (slice(0, 1024), slice(1024, 2048)):
            np.testing.assert_array_equal(
                out[run], single.transform(channel[run], maxis[run])
            )
        shared = BaselineCorrection(2, method="shared").transform(channel, maxis)
        np.testing.assert_allclose(shared, out, atol=0.05)
        # the corrected channel can be processed further
        ifg.data["O2A"] = out
        amplitude, _, _ = ProcessSingleChannel(order=2, simpleoutput=True).transform(
            ifg
        )
        self.assertTrue(np.all(np.isfinite(amplitude)))


class TestDetectJumps(SimulatedMap):
    def test_estimate_burst_region(self):
        self.assertEqual(
            Tools.estimate_burst_region(self.ifg, self.maxis), (BURST - 25, BURST + 25)
        )
        with self.assertRaises(ValueError):
            Tools.estimate_burst_region(self.ifg * np.nan, self.maxis)

    def test_detect_jumps(self):
        self.assertEqual(Tools.detect_jumps(self.ifg, self.maxis), [])
        self.assertEqual(Tools.detect_jumps(self.ifg + self.jump, self.maxis), [100.5])
        ifg = self.ifg + self.jump - 1.0 * (self.maxis > 360)
        self.assertEqual(Tools.detect_jumps(ifg, self.maxis), [100.5, 360.5])
        self.assertEqual(Tools.detect_jumps(ifg, self.maxis, (90, 340)), [360.5])
        self.assertEqual(Tools.detect_jumps(ifg * np.nan, self.maxis), [])

    def test_signal_loss_is_not_jump(self):
        self.ifg[:, :, 150:152] -= 3
        self.assertEqual(Tools.detect_jumps(self.ifg, self.maxis), [])


if __name__ == "__main__":
    unittest.main()
