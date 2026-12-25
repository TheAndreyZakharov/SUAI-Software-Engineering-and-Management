"""Проверка результата на фактических исходных файлах и отсутствия заглядывания вперёд."""
import json
import math
import unittest
import numpy as np
import pandas as pd
from lib.common import PREPARED, RAW, RESULTS, CONFIG, monthly, metrics
from lib.models import fit_forecast


@unittest.skipUnless((RESULTS/"2-3-prognozirovanie/2-3-test-s-obnovleniem.csv").exists(),"Сначала нужен расчёт 2.1–2.3")
class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.monthly=monthly()
        cls.pred=pd.read_csv(RESULTS/"2-3-prognozirovanie/2-3-test-s-obnovleniem.csv",parse_dates=["origin","target"])
        cls.meta=json.loads((RESULTS/"2-2-sglazhivanie/2-2-modeli-i-parametry.json").read_text())

    def test_original_row_count_and_return_reconciliation(self):
        sources=[pd.read_csv(p,sep=";",skiprows=2).dropna(how="all") for p in RAW.glob("*.csv")]
        raw=pd.concat(sources).sort_values("begin").drop_duplicates("begin")
        merged=pd.read_csv(PREPARED/"2-1-obedinennye-dnevnye-dannye.csv")
        self.assertEqual(len(raw),len(merged))
        self.assertEqual(self.monthly.n_candles.sum(),len(merged))
        self.assertEqual(self.monthly.n_returns.sum(),len(merged)-1)
        self.assertFalse(merged.date.duplicated().any())

    def test_volatility_against_independent_scalar_calculation(self):
        merged=pd.read_csv(PREPARED/"2-1-obedinennye-dnevnye-dannye.csv")
        grouped={}
        prices=merged.close.tolist()
        for i in range(1,len(prices)):
            month=merged.date.iloc[i][:7]
            grouped.setdefault(month,[]).append(math.log(prices[i]/prices[i-1])**2)
        for row in self.monthly.itertuples():
            values=grouped[row.month.strftime("%Y-%m")]
            reference=100*math.sqrt(CONFIG["annualization"]*math.fsum(values)/len(values))
            self.assertAlmostEqual(row.volatility,reference,places=7)

    def test_all_models_have_identical_target_dates_for_each_horizon(self):
        ntest=int((self.monthly["sample"]=="test").sum())
        for h,group in self.pred.groupby("horizon"):
            for model,g in group.groupby("model"):
                self.assertEqual(len(g),ntest-h+1)
                self.assertTrue((g.origin<g.target).all())
                expected=g.origin+pd.DateOffset(months=int(h))
                self.assertTrue(expected.equals(g.target))
            dates=[tuple(g.target) for _,g in group.groupby("model")]
            self.assertTrue(all(d==dates[0] for d in dates))

    def test_saved_predictions_equal_fits_on_past_only(self):
        for spec in self.meta["models"]:
            subset=self.pred[self.pred.model==spec["id"]]
            for h,g in subset.groupby("horizon"):
                for row in [g.iloc[0],g.iloc[-1]]:
                    history=self.monthly[self.monthly.month<=row.origin].volatility.to_numpy()
                    reference=fit_forecast(history,spec["kind"],spec["params"],int(h)).forecast[-1]
                    self.assertAlmostEqual(reference,row.forecast,places=7)

    def test_metrics_are_computed_from_test_predictions(self):
        scores=pd.read_csv(RESULTS/"2-3-prognozirovanie/2-3-metriki-vseh-prognozov.csv")
        for row in scores[scores.protocol=="rolling"].itertuples():
            group=self.pred[(self.pred.model==row.model)&(self.pred.horizon==row.horizon)]
            result=metrics(group.actual,group.forecast)
            self.assertAlmostEqual(result["RMSE"],row.RMSE,places=7)
            self.assertAlmostEqual(result["MAE"],row.MAE,places=7)


if __name__ == "__main__": unittest.main()
