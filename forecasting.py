from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from torch import nn


WIB = timezone(timedelta(hours=7), 'WIB')
WEATHER_URL = 'https://api.open-meteo.com/v1/forecast'
WEATHER_MODEL = 'ecmwf_ifs'
LATITUDE, LONGITUDE = -6.985, 110.381
WEIGHTS_SHA256 = 'b198f091c462d1d3e1526bf9d4e72fff3d7a2d923c41e61da3556bd71d9d0b02'


class WeatherError(RuntimeError):
    """The current weather input is temporarily unavailable."""


class WindowError(ValueError):
    """The requested date does not have a usable temperature window."""


class MaximumTemperatureLSTM(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.recurrent = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, windows):
        _, (hidden, _) = self.recurrent(windows.unsqueeze(-1))
        return self.output(hidden[-1])


@dataclass(frozen=True)
class Forecast:
    window: pd.DataFrame
    target_date: date
    lstm_c: float
    baseline_c: float


@dataclass(frozen=True)
class Forecaster:
    model: MaximumTemperatureLSTM
    mean_c: float
    scale_c: float
    window_days: int
    max_gap: int

    @classmethod
    def load(cls, assets: Path):
        config = json.loads((assets / 'model_config.json').read_text(encoding='utf-8'))
        scaling = config['scaling']
        missing = config['missing_input']
        if (
            config['architecture'] != 'LSTM'
            or config['target'] != 'next_day_max_temperature'
            or config['unit'] != 'Celsius'
            or config['window_input_shape'] != ['batch', config['window_days']]
            or config['window_order'] != 'oldest_to_newest'
            or scaling['method'] != 'standardization'
            or missing['method'] != 'forward_fill'
            or not missing['last_input_day_must_be_observed']
            or not np.isfinite([scaling['mean_c'], scaling['scale_c']]).all()
            or scaling['scale_c'] <= 0
        ):
            raise ValueError('Konfigurasi model tidak cocok dengan format inferensi aplikasi.')
        weights = assets / 'model_suhu_semarang.pt'
        if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA256:
            raise ValueError('Checkpoint berbeda dari checkpoint Run All yang diverifikasi.')
        torch.set_num_threads(2)
        model = MaximumTemperatureLSTM(config['hidden_units'])
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        model.eval()
        return cls(model, scaling['mean_c'], scaling['scale_c'],
                   config['window_days'], missing['max_consecutive_days'])

    def predict(self, history: pd.Series, origin: date) -> Forecast:
        origin_ts = pd.Timestamp(origin)
        requested = pd.date_range(end=origin_ts, periods=self.window_days + self.max_gap)
        temperatures = history.reindex(requested)
        if pd.isna(temperatures.iloc[-1]):
            raise WindowError('Suhu pada tanggal akhir riwayat belum tersedia.')
        filled = temperatures.ffill(limit=self.max_gap).iloc[-self.window_days:]
        if filled.isna().any():
            raise WindowError('Riwayat 14 hari belum lengkap. Pilih tanggal lain atau perbarui data.')
        original = temperatures.iloc[-self.window_days:]
        window = pd.DataFrame({'temperature_c': filled, 'imputed': original.isna()})
        window.index.name = 'date'
        normalized = ((filled.to_numpy(dtype=np.float64) - self.mean_c) / self.scale_c).astype(np.float32)
        with torch.inference_mode():
            scaled_forecast = self.model(torch.from_numpy(normalized[None, :])).item()
        return Forecast(window, origin + timedelta(days=1),
                        scaled_forecast * self.scale_c + self.mean_c, float(original.iloc[-1]))


def as_temperature_series(dates, values) -> pd.Series:
    index = pd.DatetimeIndex(pd.to_datetime(dates, format='%Y-%m-%d', errors='raise'))
    if index.hasnans or index.has_duplicates:
        raise ValueError('Tanggal riwayat hilang atau ganda.')
    numbers = pd.to_numeric(pd.Series(values), errors='coerce').astype(float)
    return pd.Series(numbers.where(numbers.between(-10, 60)).to_numpy(), index=index,
                     name='temperature_c').sort_index()


def read_historical_series(assets: Path) -> pd.Series:
    data = pd.read_csv(assets / 'dataset_semarang_tx_daily.csv', usecols=['date', 'tx_observed_c'])
    return as_temperature_series(data['date'], data['tx_observed_c'])


def fetch_open_meteo(origin: date) -> tuple[pd.Series, datetime]:
    """Return values through the forecast origin, with today's maximum as an estimate."""
    params = {
        'latitude': LATITUDE,
        'longitude': LONGITUDE,
        'start_date': (origin - timedelta(days=29)).isoformat(),
        'end_date': origin.isoformat(),
        'daily': 'temperature_2m_max',
        'timezone': 'Asia/Jakarta',
        'temperature_unit': 'celsius',
        'models': WEATHER_MODEL,
    }
    try:
        response = requests.get(WEATHER_URL, params=params, timeout=(4, 8))
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise WeatherError('Open-Meteo belum dapat dihubungi. Coba perbarui atau buka Demo historis.') from exc

    try:
        if payload['daily_units']['temperature_2m_max'] != '°C':
            raise ValueError('Unexpected temperature unit')
        daily = payload['daily']
        series = as_temperature_series(daily['time'], daily['temperature_2m_max'])
    except (KeyError, TypeError, ValueError) as exc:
        raise WeatherError('Format data Open-Meteo berubah. Coba perbarui atau buka Demo historis.') from exc
    return series.loc[:pd.Timestamp(origin)], datetime.now(WIB)
