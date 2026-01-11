import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import asyncio
import aiohttp
from concurrent.futures import ThreadPoolExecutor
import time

st.set_page_config(page_title='Анализ температуры', layout='wide')

def calculate_moving_average(df, window=30):
    # Cкользящее среднее с окном 30 дней
    return df.sort_values('timestamp').set_index('timestamp')['temperature'].rolling(window=window).mean()

def calculate_trend(df):
    # Тренд
    df_sorted = df.sort_values('timestamp')
    timestamps_numeric = (df_sorted['timestamp'] - df_sorted['timestamp'].min()).dt.days.values
    temperatures = df_sorted['temperature'].values
    coeffs = np.polyfit(timestamps_numeric, temperatures, 1)
    trend_line = np.polyval(coeffs, timestamps_numeric)
    return df_sorted['timestamp'].values, trend_line

def calculate_seasonal_stats(df):
    # Ср. температура и ст. отклонение для каждого сезона
    return df.groupby('season')['temperature'].agg(['mean', 'std']).to_dict('index')

def detect_anomalies(df, seasonal_stats):
    # Обнарудение аномалий (если температура вне двух ст. отклонений)
    anomalies = []
    for _, row in df.iterrows():
        season = row['season']
        mean = seasonal_stats[season]['mean']
        std = seasonal_stats[season]['std']
        anomalies.append(abs(row['temperature'] - mean) > 2 * std)
    return anomalies

def analyze_city(city_df):
    # Анализ данных для города
    moving_avg = calculate_moving_average(city_df)
    trend_dates, trend_values = calculate_trend(city_df)
    seasonal_stats = calculate_seasonal_stats(city_df)
    city_df = city_df.copy()
    city_df['anomaly'] = detect_anomalies(city_df, seasonal_stats)
    return moving_avg, trend_dates, trend_values, seasonal_stats, city_df

# Распараллеливание анализа:
def analyze_data_parallel(df):
    # Распараллеливание по городам
    cities = df['city'].unique()
    def analyze_city_wrapper(city):
        city_df = df[df['city'] == city].copy()
        return city, analyze_city(city_df)
    with ThreadPoolExecutor() as executor:
        results = dict(executor.map(analyze_city_wrapper, cities))
    return results

def analyze_data_sequential(df):
    # Последовательный анализ данных
    results = {}
    for city in df['city'].unique():
        city_df = df[df['city'] == city].copy()
        results[city] = analyze_city(city_df)
    return results

def get_current_temperature_sync(city, api_key):
    # Синхронный запрос на OpenWeatherMap API
    url = 'http://api.openweathermap.org/data/2.5/weather'
    params = {'q': city, 'appid': api_key, 'units': 'metric'}
    try:
        response = requests.get(url, params=params, timeout=5)
        if response.status_code == 200:
            return response.json()['main']['temp'], None
        return None, response.json()
    except Exception as e:
        return None, {'error': str(e)}

async def get_current_temperature_async(session, city, api_key):
    # Асинхронный запрос наOpenWeatherMap API
    url = 'http://api.openweathermap.org/data/2.5/weather'
    params = {'q': city, 'appid': api_key, 'units': 'metric'}
    try:
        async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=5)) as response:
            if response.status == 200:
                data = await response.json()
                return data['main']['temp'], None
            return None, await response.json()
    except Exception as e:
        return None, {'error': str(e)}
# Т.к. запрос один, то разница минимальна.

def get_season_from_month(month):
    # Сопоставление месяцев с сезонами
    month_to_season = {12: 'winter', 1: 'winter', 2: 'winter',
                       3: 'spring', 4: 'spring', 5: 'spring',
                       6: 'summer', 7: 'summer', 8: 'summer',
                       9: 'autumn', 10: 'autumn', 11: 'autumn'}
    return month_to_season[month]

st.title('Анализ температурных данных и мониторинг текущей температуры через OpenWeatherMap API')

uploaded_file = st.file_uploader('Загрузите файл temperature_data.csv', type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    cities = sorted(df['city'].unique())
    selected_city = st.selectbox('Выберите город', cities)
    
    st.subheader('Сравнение производительности анализа')
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button('Анализ без распараллеливания'):
            start = time.time()
            results_seq = analyze_data_sequential(df)
            time_seq = time.time() - start
            st.metric('Время выполнения', f'{time_seq:.2f} сек')
            st.session_state['analysis_results'] = results_seq
            st.session_state['time_seq'] = time_seq
    
    with col2:
        if st.button('Анализ с распараллеливанием'):
            start = time.time()
            results_par = analyze_data_parallel(df)
            time_par = time.time() - start
            st.metric('Время выполнения', f'{time_par:.2f} сек')
            st.session_state['analysis_results'] = results_par
            st.session_state['time_par'] = time_par
            if 'time_seq' in st.session_state:
                speedup = st.session_state['time_seq'] / time_par
                st.info(f'Ускорение: {speedup:.2f}x')
    
    if 'analysis_results' in st.session_state and selected_city in st.session_state['analysis_results']:
        moving_avg, trend_dates, trend_values, seasonal_stats, city_df_analyzed = st.session_state['analysis_results'][selected_city]
        
        st.subheader(f'Статистическая информация: {selected_city}')
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric('Средняя', f'{city_df_analyzed["temperature"].mean():.1f}°C')
        with col2:
            st.metric('Медиана', f"{city_df_analyzed['temperature'].median():.1f}°C")
        with col3:
            st.metric('Ст. отклонение', f"{city_df_analyzed['temperature'].std():.1f}°C")
        with col4:
            st.metric('Аномалии', f"{city_df_analyzed['anomaly'].sum()}")
        
        st.subheader('Временной ряд температур')
        fig = go.Figure()
        
        normal_data = city_df_analyzed[~city_df_analyzed['anomaly']]
        fig.add_trace(go.Scatter(
            x=normal_data['timestamp'], y=normal_data['temperature'],
            mode='markers', name='Нормальная температура', marker=dict(color='blue', size=3)
        ))
        
        anomaly_data = city_df_analyzed[city_df_analyzed['anomaly']]
        fig.add_trace(go.Scatter(
            x=anomaly_data['timestamp'], y=anomaly_data['temperature'],
            mode='markers', name='Аномалии', marker=dict(color='red', size=5)
        ))
        
        fig.add_trace(go.Scatter(
            x=moving_avg.index, y=moving_avg.values,
            mode='lines', name='Скользящее среднее (30 дней)', line=dict(color='green', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=trend_dates, y=trend_values,
            mode='lines', name='Долгосрочный тренд', line=dict(color='orange', width=2, dash='dash')
        ))
        
        fig.update_layout(xaxis_title='Дата', yaxis_title='Температура (градусов Цельсия)', hovermode='x unified', height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader('Сезонные профили')
        seasons = ['winter', 'spring', 'summer', 'autumn']
        season_names = {'winter': 'Зима', 'spring': 'Весна', 'summer': 'Лето', 'autumn': 'Осень'}
        
        means = [seasonal_stats[s]['mean'] for s in seasons]
        stds = [seasonal_stats[s]['std'] for s in seasons]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=[season_names[s] for s in seasons], y=means,
            name='Средняя температура', error_y=dict(type='data', array=stds),
            marker_color='lightblue'
        ))
        fig.update_layout(yaxis_title='Температура (градусов Цельсия)', height=400)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader('Текущая температура')
        api_key = st.text_input('OpenWeatherMap API Key', type='password')
        
        if api_key:
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button('Получить температуру (синхронно)'):
                    current_temp, error = get_current_temperature_sync(selected_city, api_key)
                    if error:
                        if error.get('cod') == 401:
                            st.error('Неверный API ключ')
                        else:
                            st.error(f'Ошибка: {error}')
                    else:
                        st.session_state['current_temp'] = current_temp
                        st.session_state['api_method'] = 'sync'
            
            with col2:
                if st.button('Получить температуру (асинхронно)'):
                    async def fetch_async():
                        async with aiohttp.ClientSession() as session:
                            return await get_current_temperature_async(session, selected_city, api_key)
                    current_temp, error = asyncio.run(fetch_async())
                    if error:
                        if error.get('cod') == 401:
                            st.error('Неверный API ключ')
                        else:
                            st.error(f'Ошибка: {error}')
                    else:
                        st.session_state['current_temp'] = current_temp
                        st.session_state['api_method'] = 'async'
            
            if 'current_temp' in st.session_state:
                current_temp = st.session_state['current_temp']
                current_season = get_season_from_month(pd.Timestamp.now().month)
                season_mean = seasonal_stats[current_season]['mean']
                season_std = seasonal_stats[current_season]['std']
                season_name = {'winter': 'зимы', 'spring': 'весны', 'summer': 'лета', 'autumn': 'осени'}[current_season]
                
                st.metric('Текущая температура', f'{current_temp:.1f} градусов Цельсия')
                method_name = 'Асинхронный' if st.session_state.get('api_method') == 'async' else 'Синхронный'
                st.info(f'Метод получения: {method_name}')
                
                if abs(current_temp - season_mean) > 2 * season_std:
                    st.warning(f'Аномальная температура, выходящая за ожидаемый диапазон {season_mean - 2*season_std:.1f} - {season_mean + 2*season_std:.1f} градусов Цельсия')
                else:
                    st.success(f'Температура в норме для {season_name}')
                st.info(f'Норма для {season_name}: {season_mean:.1f} градусов Цельсия (σ={season_std:.1f} градусов Цельсия)')
    else:
        st.info('Выполните анализ данных, нажав одну из кнопок выше')
        
else:
    st.info('Загрузите файл temperature_data.csv')
