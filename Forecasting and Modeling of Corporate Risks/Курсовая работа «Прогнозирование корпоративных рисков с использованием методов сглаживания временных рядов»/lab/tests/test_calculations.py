"""Контроль формул на примерах с известным ответом и независимой реализацией."""
import unittest
import numpy as np
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt
from lib.models import fit_forecast, weighted_mean, centered_ma
from lib.common import metrics


class FormulaTests(unittest.TestCase):
    def test_weighted_average_gives_newest_value_largest_weight(self):
        self.assertAlmostEqual(weighted_mean([1,2,10]),35/6)

    def test_even_centering_uses_correct_date(self):
        result=centered_ma([10,14,13,17,19],4)
        self.assertAlmostEqual(result[2],14.625)
        self.assertTrue(np.isnan(result[[0,1,3,4]]).all())

    def test_odd_centering(self):
        np.testing.assert_allclose(centered_ma([1,2,3,4,5],3),[np.nan,2,3,4,np.nan],equal_nan=True)

    def test_recursive_average_never_uses_future_actuals(self):
        result=fit_forecast([1,2,3],"ma",{"window":3},3)
        np.testing.assert_allclose(result.forecast,[2,7/3,22/9])

    def test_sap_signed_increment_and_endpoint(self):
        result=fit_forecast([10,100,4],"sap",horizon=2)
        self.assertEqual(result.coefficients["mean_increment"],-3)
        np.testing.assert_allclose(result.fitted,[10,7,4])
        np.testing.assert_allclose(result.forecast,[1,-2])

    def test_linear_regression_recovers_known_line(self):
        y=4+3*np.arange(1,25)
        result=fit_forecast(y,"linear",horizon=3)
        np.testing.assert_allclose(result.forecast,[79,82,85])
        self.assertAlmostEqual(result.coefficients["a"],4)
        self.assertAlmostEqual(result.coefficients["b"],3)

    def test_ses_matches_statsmodels(self):
        y=np.array([12,14,9,11,19,7,16.],float)
        reference=SimpleExpSmoothing(y,initialization_method="known",initial_level=y[0]).fit(smoothing_level=.3,optimized=False)
        result=fit_forecast(y,"ses",{"alpha":.3},6)
        np.testing.assert_allclose(result.forecast,reference.forecast(6),rtol=1e-12)

    def test_holt_matches_statsmodels_with_same_initial_state(self):
        y=np.array([12,14,9,11,19,7,16.],float)
        reference=Holt(y[1:],initialization_method="known",initial_level=y[0],initial_trend=y[1]-y[0]).fit(smoothing_level=.3,smoothing_trend=.2,optimized=False)
        result=fit_forecast(y,"holt",{"alpha":.3,"beta":.2},6)
        np.testing.assert_allclose(result.forecast,reference.forecast(6),rtol=1e-12)

    def test_holt_winters_manual_example_and_repeated_season(self):
        result=fit_forecast([10,14,12,16,14,18],"hw",{"alpha":.5,"beta":.2,"gamma":.3,"period":2},3)
        np.testing.assert_allclose(result.forecast,[15.49,20.29,17.57],rtol=1e-12)

    def test_holt_winters_recovers_pure_seasonality(self):
        y=np.tile([97.,99.,101.,103.],10)
        result=fit_forecast(y,"hw",{"alpha":.3,"beta":.1,"gamma":.2,"period":4},10)
        np.testing.assert_allclose(result.forecast,np.tile([97,99,101,103],3)[:10])

    def test_metrics_known_values_and_zero_mape_guard(self):
        result=metrics([10,20],[12,17])
        self.assertAlmostEqual(result["MAE"],2.5)
        self.assertAlmostEqual(result["RMSE"],np.sqrt(6.5))
        self.assertAlmostEqual(result["MAPE"],17.5)
        self.assertIsNone(metrics([0,1],[1,1])["MAPE"])

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError): fit_forecast([1,np.nan],"sap")
        with self.assertRaises(ValueError): fit_forecast([1,2],"ma",{"window":3})


if __name__ == "__main__":
    unittest.main()
