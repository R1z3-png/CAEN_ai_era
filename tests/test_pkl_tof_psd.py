import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scripts.psd.pkl_events import prepare_events, label_window
from scripts.psd import plotting

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    return pd.DataFrame({"samples_ch1": [np.arange(5.) for _ in range(8)],
        "qdc_lg_ch1": [2, 2, 2, 2, 2, 0, np.inf, 2],
        "qdc_sg_ch1": [1, 1, -1, 3, 1, 1, 1, 1],
        "tof_ch2": np.array([-1, 0, 1, 2, 3, 1, 1, np.nan])*1e-9,
        "tofE_ch2": np.ones(8)}, index=[4]*8)


class PKLTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_identity_boundaries_invalid_and_empty(self):
        original = fixture()
        events = prepare_events(original)
        label_window(events, 0, 2)
        self.assertEqual(events.class_label.tolist(), [0,1,1,1,0,1,1,0])
        self.assertEqual(events.event_id.tolist(), list(range(8)))
        self.assertIs(events.samples_ch1.iloc[0], original.samples_ch1.iloc[0])
        np.testing.assert_allclose(events.PSD.iloc[:4], [.5,.5,-.5,1.5])
        self.assertTrue(events.PSD.iloc[5:7].isna().all())
        self.assertFalse(events.valid_tof.iloc[-1])
        label_window(events, 20, 30)
        self.assertEqual(events.class_label.sum(), 0)
        for bounds in [(2,2), (3,1), (np.nan,2)]:
            with self.assertRaises(ValueError): label_window(events,*bounds)

    def test_histograms(self):
        e=label_window(prepare_events(fixture()), 0, 2)
        _,_,c,_,outside=plotting.time_histogram(e.tof_ns,bins=8)
        self.assertEqual(c.sum(),7)
        self.assertEqual(outside,0)
        _,_,c,chosen,outside=plotting.psd_histogram(e.Q_long,e.PSD,selected=e.in_tof_window)
        self.assertEqual(c.sum(),6)
        self.assertEqual(chosen.sum(),3)
        _,_,c,chosen,outside=plotting.psd_histogram(e.Q_long,e.PSD,selected=e.in_tof_window,
            ranges=((1,3),(0,1)))
        self.assertEqual(c.sum(),4)
        self.assertEqual(outside,2)
        plotting.classic_density(e.Q_long[e.valid_psd],e.PSD[e.valid_psd],.5,"Q")

    def test_explicit_bins_ignore_outliers_without_changing_events(self):
        x = np.array([100., 200., 300000.])
        psd = np.array([.6, .8, 10000.])
        _, ax, counts, _, outside = plotting.psd_histogram(
            x, psd, bins=(500, 400), ranges=((0, 15000), (0, 1)))
        self.assertEqual(counts.shape, (500, 400))
        self.assertEqual(counts.sum(), 2)
        self.assertEqual(outside, 1)
        np.testing.assert_array_equal(ax.get_xlim(), [0, 15000])
        np.testing.assert_array_equal(ax.get_ylim(), [0, 1])
        self.assertEqual(psd[-1], 10000.)

    def test_window_only_histogram_and_empty_window(self):
        events = label_window(prepare_events(fixture()), 0, 2)
        for left, right, expected in [(0, 2, 3), (20, 30, 0)]:
            label_window(events, left, right)
            mask = events.in_tof_window.to_numpy()
            _, ax, counts, chosen, outside = plotting.psd_histogram(
                events.Q_long.to_numpy()[mask], events.PSD.to_numpy()[mask],
                ranges=((0, 3), (-1, 2)))
            self.assertEqual(counts.sum(), expected)
            self.assertEqual(chosen.sum(), 0)
            self.assertIsNone(ax.get_legend())
            self.assertEqual(len(events), 8)

    def test_psd_count_histogram_before_after_and_empty(self):
        psd = np.array([0., .25, .5, 1., -1., 2., np.nan, np.inf])
        _, ax, before, edges, outside = plotting.psd_counts_histogram(psd, bins=4)
        np.testing.assert_array_equal(before, [1, 1, 1, 1])
        self.assertEqual(outside, 2)
        self.assertEqual(ax.get_ylabel(), "Число событий")
        for selected, expected in [(np.array([True, False, True, True, False, False, False, False]), 3),
                                   (np.zeros(len(psd), dtype=bool), 0)]:
            _, _, after, after_edges, _ = plotting.psd_counts_histogram(psd[selected], bins=4)
            self.assertEqual(after.sum(), expected)
            np.testing.assert_array_equal(after_edges, edges)
        for name in ["pkl_tof_psd", "classic_2_window"]:
            notebook=json.loads((ROOT/f"notebooks/processing/{name}.ipynb").read_text(encoding="utf-8"))
            calls=["".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"
                   and "plotting.psd_counts_histogram(" in "".join(c["source"])]
            self.assertEqual(len(calls), 2)

    def test_validation(self):
        for bad in [[], fixture().drop(columns="tof_ch2")]:
            with self.assertRaises(ValueError): prepare_events(bad)
        bad=fixture(); bad["qdc_lg_ch1"]="oops"
        with self.assertRaisesRegex(ValueError,"qdc_lg_ch1"): prepare_events(bad)

    def test_notebook_in_clean_namespace(self):
        notebook=json.loads((ROOT/"notebooks/processing/pkl_tof_psd.ipynb").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"events.pkl"; fixture().to_pickle(path)
            with patch("tkinter.Tk"), patch("tkinter.filedialog.askopenfilename",return_value=str(path)), patch("matplotlib.pyplot.show"):
                namespace={}
                for i,cell in enumerate(notebook["cells"]):
                    if cell["cell_type"]=="code":
                        exec(compile("".join(cell["source"]),f"cell {i}","exec"),namespace)
                self.assertEqual(len(namespace["events_df"]),8)
                self.assertIn("class_label",namespace["events_df"])
