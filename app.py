from datetime import datetime, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from forecasting import Forecaster, WIB, WeatherError, WindowError, fetch_open_meteo, read_historical_series


APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / 'assets'
MONTHS = ('Januari', 'Februari', 'Maret', 'April', 'Mei', 'Juni', 'Juli', 'Agustus',
          'September', 'Oktober', 'November', 'Desember')
HISTORY_COLOR = '#25665d'
MODEL_COLOR = '#a94428'
BASELINE_COLOR = '#4d605b'
ACTUAL_COLOR = '#192f2a'

st.set_page_config(page_title='Suhu maksimum Semarang', layout='wide')
st.html(APP_DIR / 'dashboard.css')


def format_date(day):
    return f'{day.day} {MONTHS[day.month - 1]} {day.year}'


def format_temp(value):
    return f'{value:.2f}'.replace('.', ',') + ' °C'


@st.cache_resource
def load_model():
    return Forecaster.load(ASSETS)


@st.cache_data
def load_history():
    return read_historical_series(ASSETS)


@st.cache_data(ttl=600, max_entries=4, show_spinner=False)
def get_recent_history(origin):
    return fetch_open_meteo(origin)


def forecast_chart(forecast, actual, *, is_live):
    history = forecast.window.reset_index()
    history['date_label'] = history['date'].dt.strftime('%d/%m/%Y')
    history['date'] = history['date'].dt.tz_localize('UTC')
    history['jenis'] = 'Riwayat Open-Meteo' if is_live else 'Riwayat stasiun'
    history.loc[history['imputed'], 'jenis'] = 'Isian dari suhu sebelumnya'
    if is_live:
        history.loc[history.index[-1], 'jenis'] = 'Estimasi hari ini'
    last = history.iloc[-1]
    after = pd.Timestamp(forecast.target_date, tz='UTC')
    projection = pd.DataFrame({
        'date': [last['date'], after], 'temperature_c': [forecast.baseline_c, forecast.lstm_c],
    })
    comparison = {'Prediksi LSTM': forecast.lstm_c, 'Baseline': forecast.baseline_c}
    if actual is not None:
        comparison['Suhu aktual'] = actual
    markers = pd.DataFrame([
        {'date': after, 'temperature_c': value, 'jenis': kind,
         'date_label': forecast.target_date.strftime('%d/%m/%Y')}
        for kind, value in comparison.items()
    ])
    all_values = history['temperature_c'].tolist() + markers['temperature_c'].tolist()
    low, high = min(all_values) - 0.8, max(all_values) + 0.8
    x = alt.X('date:T', title=None, axis=alt.Axis(format='%d/%m', tickCount=5, labelAngle=0),
              scale=alt.Scale(type='utc'))
    y = alt.Y('temperature_c:Q', title=None, axis=alt.Axis(tickCount=5, tickMinStep=0.5),
              scale=alt.Scale(domain=[low, high], zero=False, nice=False))
    tooltip = [alt.Tooltip('date_label:N', title='Tanggal'),
               alt.Tooltip('jenis:N', title='Data'),
               alt.Tooltip('temperature_c:Q', title='Suhu (°C)', format='.2f')]
    target_rule = alt.Chart(markers.iloc[[0]]).mark_rule(color='#a7b3aa', strokeDash=[3, 4]).encode(x=x)
    observed = alt.Chart(history).mark_line(color=HISTORY_COLOR, strokeWidth=2.5).encode(x=x, y=y)
    dots = alt.Chart(history).mark_point(filled=True, size=46, opacity=1).encode(
        x=x, y=y, tooltip=tooltip, color=alt.condition(
            alt.FieldOneOfPredicate(field='jenis', oneOf=['Estimasi hari ini', 'Isian dari suhu sebelumnya']),
            alt.value(BASELINE_COLOR), alt.value(HISTORY_COLOR),
        ),
    )
    continuation = alt.Chart(projection).mark_line(color=MODEL_COLOR, strokeDash=[5, 4], strokeWidth=2).encode(x=x, y=y)
    actual_points = alt.Chart(markers).mark_point(filled=True, size=94, opacity=1).encode(
        x=x, y=y, tooltip=tooltip,
        color=alt.Color('jenis:N', scale=alt.Scale(
            domain=['Prediksi LSTM', 'Baseline', 'Suhu aktual'],
            range=[MODEL_COLOR, BASELINE_COLOR, ACTUAL_COLOR],
        ), legend=None),
        shape=alt.Shape('jenis:N', scale=alt.Scale(
            domain=['Prediksi LSTM', 'Baseline', 'Suhu aktual'],
            range=['diamond', 'square', 'triangle-up'],
        ), legend=None),
    )
    chart = (
        (target_rule + observed + dots + continuation + actual_points)
        .properties(height=253, description='Suhu maksimum 14 hari dan perbandingan pada tanggal target, dalam derajat Celsius.')
        .configure(background='transparent', font='Segoe UI')
        .configure_view(stroke=None)
        .configure_axis(domain=False, labelColor='#4c6058', labelFontSize=12, gridColor='#dbe2da',
                        tickSize=0, labelPadding=9)
        .configure_axisX(grid=False)
    )
    st.altair_chart(chart, width='stretch', theme=None)


def show_forecast(forecast, actual=None, *, is_live):
    value = f'{forecast.lstm_c:.2f}'.replace('.', ',')
    comparison = [('Baseline suhu terakhir', forecast.baseline_c)]
    if actual is not None:
        comparison.append(('Suhu aktual', actual))
    comparison_rows = ''.join(
        f'<div><dt>{name}</dt><dd>{format_temp(temperature)}</dd></div>'
        for name, temperature in comparison
    )
    start, end = forecast.window.index[[0, -1]]
    filled = int(forecast.window['imputed'].sum())
    with st.container(key='prediction-layout'):
        prediction, history = st.columns([1, 1.75], gap='large')
        with prediction:
            st.html(f"""
                <section class="forecast-panel" aria-labelledby="forecast-date">
                  <p class="forecast-model">Prediksi LSTM</p>
                  <h2 id="forecast-date">{format_date(forecast.target_date)}</h2>
                  <p class="forecast-number">{value} <span>°C</span></p>
                  <dl class="forecast-comparison">{comparison_rows}</dl>
                </section>
            """)
        with history:
            st.html(f"""
                <div class="chart-heading">
                  <h2>Riwayat suhu</h2>
                  <p>{format_date(start)} – {format_date(end)} <span>°C</span></p>
                </div>
            """)
            forecast_chart(forecast, actual, is_live=is_live)
            actual_key = '<li><span class="swatch actual" aria-hidden="true"></span>Suhu aktual</li>' if actual is not None else ''
            st.html(f"""
                <ul class="chart-legend" aria-label="Keterangan grafik">
                  <li><span class="swatch history" aria-hidden="true"></span>Riwayat</li>
                  <li><span class="swatch prediction" aria-hidden="true"></span>Prediksi LSTM</li>
                  <li><span class="swatch baseline" aria-hidden="true"></span>Baseline</li>
                  {actual_key}
                </ul>
            """)
            if filled:
                st.caption(f'{filled} hari dalam riwayat memakai suhu terakhir yang tersedia.')


@st.fragment(run_every='15m')
def latest_view(model):
    with st.container(key='mode-tools'):
        source, action = st.columns([1.65, 1], gap='medium', vertical_alignment='center')
        source.markdown('**Open-Meteo**  \nRiwayat Semarang dan estimasi maksimum hari ini')
        if action.button('Perbarui riwayat', key='refresh', width='stretch'):
            get_recent_history.clear()
    origin = datetime.now(WIB).date()
    try:
        with st.spinner('Mengambil riwayat suhu Semarang…'):
            history, fetched_at = get_recent_history(origin)
        result = model.predict(history, origin)
    except WeatherError as exc:
        st.warning(str(exc))
        return
    except WindowError as exc:
        st.warning(f'{exc} Buka Demo historis untuk mencoba dengan arsip stasiun.')
        return

    show_forecast(result, is_live=True)
    with st.container(key='source-notes'):
        st.caption(
            f'Data diambil pukul {fetched_at:%H:%M} WIB pada {format_date(fetched_at)}. '
            'Pembaruan otomatis setiap 15 menit selama halaman terbuka. '
            '[Dokumentasi Open-Meteo](https://open-meteo.com/en/docs)'
        )
        st.caption('Uji model memakai pengamatan stasiun BMKG. '
                   'Akurasi untuk data Open-Meteo belum diukur.')


def historical_view(model):
    history = load_history()
    last_target = history.dropna().index[-1]
    with st.container(key='mode-tools'):
        source, action = st.columns([1.65, 1], gap='medium', vertical_alignment='center')
        source.markdown('**Arsip Stasiun Klimatologi Jawa Tengah**  \nPengamatan harian Semarang, 2020–2023')
        origin = action.date_input(
            'Tanggal akhir riwayat', value=(last_target - timedelta(days=1)).date(),
            min_value=history.index[0].date(), max_value=history.index[-1].date(),
            key='origin', format='DD/MM/YYYY',
        )
    if origin is None:
        st.warning('Pilih tanggal akhir riwayat untuk menghitung prediksi.')
        return
    try:
        forecast = model.predict(history, origin)
    except WindowError as exc:
        st.warning(str(exc))
        return
    measured = history.get(pd.Timestamp(forecast.target_date))
    show_forecast(forecast, actual=None if pd.isna(measured) else float(measured), is_live=False)
    with st.container(key='source-notes'):
        st.caption('[Dataset Semarang di Kaggle](https://www.kaggle.com/datasets/kingki19/semarang-daily-climate-data-2020-2023)')


with st.container(key='masthead'):
    title, controls = st.columns([1.6, 1], gap='medium', vertical_alignment='bottom')
    with title:
        st.title('Suhu maksimum Semarang')
        st.caption('Prediksi satu hari ke depan dari 14 hari riwayat suhu.')
    mode = controls.radio(
        'Sumber riwayat', ['Terbaru', 'Demo historis'], horizontal=True, key='source_mode',
    )
model = load_model()
if mode == 'Terbaru':
    latest_view(model)
else:
    historical_view(model)

with st.expander('Hasil uji model pada arsip stasiun'):
    metrics = pd.read_csv(ASSETS / 'metrics_summary.csv')
    table = metrics[['model', 'test_mae_mean_c', 'test_rmse_mean_c']].copy()
    table['model'] = table['model'].replace({'Persistence': 'Baseline suhu terakhir'})
    table.columns = ['Model', 'MAE (°C)', 'RMSE (°C)']
    st.dataframe(table.round(3), hide_index=True, width='stretch')
    st.caption('141 target uji. MAE dan RMSE MLP serta LSTM dirata-ratakan dari tiga seed. '
               'Pada data uji ini, baseline memiliki MAE terendah dan MLP memiliki RMSE terendah.')
    st.caption('Aplikasi memakai checkpoint LSTM seed 2026 yang dipilih berdasarkan validasi. '
               'MAE checkpoint itu pada bagian uji sebesar 1,293 °C.')
