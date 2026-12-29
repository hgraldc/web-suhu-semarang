from datetime import date, timedelta
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

from forecasting import Forecaster, WeatherError, WindowError, fetch_open_meteo, read_historical_series


ASSETS = Path(__file__).resolve().parents[1] / 'assets'


class ForecastingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Forecaster.load(ASSETS)
        cls.history = read_historical_series(ASSETS)

    def test_two_kaggle_inference_examples(self):
        examples = json.loads((ASSETS / 'inference_examples.json').read_text(encoding='utf-8'))
        self.assertEqual(len(examples), 2)
        for example in examples:
            origin = date.fromisoformat(example['input_last_date'])
            with self.subTest(origin=origin):
                result = self.model.predict(self.history, origin)
                self.assertEqual(result.target_date.isoformat(), example['target_date'])
                self.assertAlmostEqual(result.lstm_c, example['prediction_c'], places=4)
                self.assertEqual(result.window['temperature_c'].tolist(), example['window_tx_c'])
                self.assertEqual(result.window['imputed'].tolist(), example['window_input_imputed'])

    def test_insufficient_history_is_rejected(self):
        with self.assertRaisesRegex(WindowError, 'Riwayat 14 hari'):
            self.model.predict(self.history, date(2020, 1, 5))

    def test_fetch_stops_at_today(self):
        origin = date(2026, 6, 18)
        days = pd.date_range(end=origin + timedelta(days=1), periods=31)
        response = Mock()
        response.json.return_value = {
            'daily_units': {'temperature_2m_max': '°C'},
            'daily': {'time': days.strftime('%Y-%m-%d').tolist(),
                      'temperature_2m_max': [30.0] * 30 + [57.0]},
        }
        with patch('forecasting.requests.get', return_value=response) as get:
            history, _ = fetch_open_meteo(origin)
        self.assertEqual(get.call_args.kwargs['params']['end_date'], origin.isoformat())
        self.assertEqual(history.index[-1].date(), origin)
        self.assertEqual(self.model.predict(history, origin).baseline_c, 30.0)

    def test_unreachable_source_is_reported(self):
        with patch('forecasting.requests.get', side_effect=requests.Timeout):
            with self.assertRaisesRegex(WeatherError, 'Open-Meteo'):
                fetch_open_meteo(date(2026, 6, 18))


if __name__ == '__main__':
    unittest.main()
