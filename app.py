"""Stockton backyard air-quality research dashboard. Run: streamlit run app.py"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import date
from predictor import predict as predict_live, MODELS
from data_access import read_measurements, database_enabled
from autocorrelation_analysis import hourly_autocorrelation, block_bootstrap_sites, residual_acf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
O3 = 'O3_ppb'
PM = 'PM25_ug_m3'
POLLUTANTS = {'Ozone (O₃, ppb)': O3, 'PM2.5 (µg/m³)': PM}
SITE_ORDER = [f'Site{i:02d}' for i in range(1, 11)]

st.set_page_config(page_title='Stockton | Backyard Air Quality', page_icon='🌿', layout='wide')
st.markdown('''<style>
.block-container {padding-top: 1.5rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -.025em;}
[data-testid="stMetric"] {background:#f4f8f7; padding:12px 16px; border-radius: 12px;}
</style>''', unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    d = read_measurements(DATA / 'All_data_combined_long_041226.csv')
    d['dt_utc'] = pd.to_datetime(d['datetime_ca'], utc=True, errors='coerce')
    d['O3_ppb'] = pd.to_numeric(d['O3_ppm'], errors='coerce') * 1000
    d[PM] = pd.to_numeric(d[PM], errors='coerce')
    d = d.dropna(subset=['dt_utc', 'site']).sort_values('dt_utc')
    return d

@st.cache_data(show_spinner=False)
def load_predictions():
    p = DATA / 'test_predictions.csv'
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p)
    d['dt_utc'] = pd.to_datetime(d['dt'], utc=True, errors='coerce')
    d['pollutant_key'] = d['pollutant'].map({'O3_ppm': O3, 'PM25_ug_m3': PM})
    return d

@st.cache_data(show_spinner=False)
def load_scores():
    p = DATA / 'model_comparison.csv'
    return pd.read_csv(p) if p.exists() else pd.DataFrame()

@st.cache_data(show_spinner=False)
def make_pairs(data):
    govt = data.loc[data.site == 'CARB', ['dt_utc', O3, PM]].rename(columns={O3:'CARB_O3_ppb', PM:'CARB_PM25_ug_m3'})
    yards = data.loc[data.site != 'CARB'].copy()
    return yards.merge(govt, on='dt_utc', how='left', validate='many_to_one')

@st.cache_data(show_spinner=False)
def daily_means(d, pollutant, tz):
    x = d.dropna(subset=[pollutant]).copy()
    x['date'] = x['dt_utc'].dt.tz_convert(tz).dt.date
    return x.groupby(['date','site'], as_index=False)[pollutant].mean()

all_data = load_data()
pairs = make_pairs(all_data)
min_date = all_data['dt_utc'].min().date()
max_date = all_data['dt_utc'].max().date()

st.title('🌿 Stockton Backyard Air Quality')
st.caption('Data source: ' + ('PostgreSQL' if database_enabled() else 'Sanitized CSV'))
st.caption('Comparing 10 residential monitoring sites with the central CARB station • Exploratory environmental research')
st.caption('Research update: chronological ML validation results are available below; original raw observations remain unchanged.')
with st.sidebar:
    st.header('Filters')
    pollutant_label = st.radio('Pollutant', list(POLLUTANTS.keys()))
    target = POLLUTANTS[pollutant_label]
    selected_sites = st.multiselect('Backyard sites', SITE_ORDER, default=SITE_ORDER[:5])
    if not selected_sites:
        st.warning('Choose at least one backyard site.')
        st.stop()
    period = st.date_input('Date range (UTC dates)', (min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(period, tuple) and len(period) == 2:
        start_date, end_date = period
    else:
        start_date, end_date = min_date, max_date
    if start_date > end_date:
        st.error('The start date must precede the end date.')
        st.stop()
    timezone_choice = st.selectbox('Chart time zone', ['America/Los_Angeles', 'UTC'], index=0)
    st.caption('Timestamps in the source end with Z (UTC). Charts convert them to your selected zone. Please verify the original timestamp definition.')
    st.divider()
    st.caption('This distribution excludes exact household coordinates. Site-level comparisons remain available.')

lo = pd.Timestamp(start_date, tz='UTC')
hi = pd.Timestamp(end_date, tz='UTC') + pd.Timedelta(days=1)
subset = all_data.loc[(all_data.dt_utc >= lo) & (all_data.dt_utc < hi) & all_data.site.isin(['CARB']+selected_sites)].copy()
paired = pairs.loc[(pairs.dt_utc >= lo) & (pairs.dt_utc < hi) & pairs.site.isin(selected_sites)].copy()
carb_col = 'CARB_' + target
valid = paired.dropna(subset=[target, carb_col]).copy()
valid['difference'] = valid[target] - valid[carb_col]

n_samples = int(valid.shape[0]); n_days = int(valid.dt_utc.dt.floor('D').nunique())
m1,m2,m3,m4 = st.columns(4)
m1.metric('Matched backyard–CARB hours', f'{n_samples:,}')
m2.metric('Backyards selected', len(selected_sites))
m3.metric('Matched mean difference', f'{valid.difference.mean():+.2f}' if n_samples else 'N/A', help='Backyard minus CARB; ppb for ozone, µg/m³ for PM2.5')
m4.metric('Days with matched observations', f'{n_days:,}')

overview, comparison, patterns, autocorrelation, prediction, quality = st.tabs(['📈 Overview','⚖️ Backyard vs CARB','🕒 Time patterns','🔬 Autocorrelation','🤖 ML predictions','🔍 Data quality'])

with overview:
    st.subheader('Daily concentration trends')
    daily = daily_means(subset, target, timezone_choice)
    if daily.empty:
        st.info('No measurements for these filters.')
    else:
        fig = px.line(daily, x='date', y=target, color='site', category_orders={'site':['CARB']+SITE_ORDER}, title=f'Daily average {pollutant_label}')
        fig.update_layout(yaxis_title=pollutant_label, xaxis_title='', legend_title='Monitor', hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)
    left,right = st.columns([1.15,1])
    with left:
        st.subheader('Average concentration by site')
        agg = subset.groupby('site', as_index=False).agg(mean=(target,'mean'), count=(target,'count'))
        agg = agg[agg['count'] > 0].sort_values('mean')
        fig = px.bar(agg, x='mean', y='site', orientation='h', color='site', title='Unadjusted site averages')
        fig.update_layout(showlegend=False, xaxis_title=pollutant_label, yaxis_title='')
        st.plotly_chart(fig, use_container_width=True)
        st.caption('Unadjusted averages can be misleading if sites operated during different seasons. Use paired comparisons for the research question.')
    with right:
        st.subheader('Spatial visualization')
        if 'Latitude' not in subset.columns or 'Longitude' not in subset.columns or subset[['Latitude','Longitude']].isna().all().all():
            st.info('Backyard coordinates were removed from this shareable research dataset to protect participant privacy. Site comparison charts remain available.')
        else:
            st.warning('Location data is available in this dataset. Verify permission before sharing maps.')
            loc = subset.groupby('site', as_index=False).agg(lat=('Latitude','first'),lon=('Longitude','first'),mean=(target,'mean'),n=(target,'count'))
            loc = loc.dropna(subset=['lat','lon','mean'])
            loc['lat'] = loc['lat'].round(2)
            loc['lon'] = loc['lon'].round(2)
            if not loc.empty:
                fig = px.scatter_map(loc, lat='lat', lon='lon', color='mean', size='n', hover_name='site', zoom=9, height=395, map_style='open-street-map', color_continuous_scale='Viridis', size_max=19, labels={'mean':pollutant_label})
                fig.update_layout(margin=dict(l=0,r=0,t=0,b=0))
                st.plotly_chart(fig, use_container_width=True)
            st.caption('Locations rounded to two decimal degrees to protect backyard household privacy. Markers are approximate.')

with comparison:
    st.subheader('Matched-hour backyard minus CARB')
    st.write('Each difference uses the **same UTC timestamp** at a backyard monitor and at CARB. Positive = backyard higher; negative = backyard lower.')
    if valid.empty:
        st.info('No same-hour pairs for these filters.')
    else:
        stats = valid.groupby('site', as_index=False).agg(mean_difference=('difference','mean'),median_difference=('difference','median'),matched_hours=('difference','size'),paired_days=('dt_utc',lambda x:x.dt.floor('D').nunique()))
        stats = stats.sort_values('mean_difference')
        fig = px.bar(stats, x='mean_difference', y='site', orientation='h', color='mean_difference', color_continuous_scale='RdBu_r', color_continuous_midpoint=0, hover_data=['matched_hours','paired_days'])
        fig.add_vline(x=0, line_color='black', line_width=1)
        fig.update_layout(xaxis_title=f'Backyard − CARB ({"ppb" if target==O3 else "µg/m³"})', yaxis_title='', coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(stats.rename(columns={'site':'Site','mean_difference':'Mean difference','median_difference':'Median difference','matched_hours':'Matched hours','paired_days':'Paired days'}).round(2), hide_index=True, use_container_width=True)
        st.subheader('CARB versus backyard — clear site comparison')
        st.caption('Summarize all matched hours in CARB concentration bins. The blue median line and shaded 10th–90th percentile range are easier to interpret than thousands of overlapping dots.')
        st.caption('Chart version: **clarity-v3 (2026-12-02)**')
        inspect_site = st.selectbox('Backyard site', selected_sites,
            index=selected_sites.index('Site02') if 'Site02' in selected_sites else 0,
            key='clear_scatter_site_v3')
        display_mode = st.radio('Display',
            ['Median trend + range', 'Sampled raw observations'],
            horizontal=True, key='clear_scatter_mode_v3')
        site_obs = valid.loc[valid.site == inspect_site, [carb_col, target, 'dt_utc']].dropna().copy()
        if site_obs.empty:
            st.info('No matching observations for this site and period.')
        else:
            site_obs = site_obs.sort_values('dt_utc')
            unit_label = 'ppb' if target == O3 else 'µg/m³'
            plot_max = max(1., float(site_obs[[carb_col,target]].quantile(.995).max()) * 1.07)
            site_color = '#5CA9FF'
            fig = go.Figure()
            if display_mode == 'Median trend + range':
                # Equal-width CARB bins; no model fitting and no artificial adjustment.
                bin_width = 5. if target == O3 else 3.
                grouped = site_obs.copy()
                grouped['bin_left'] = np.floor(grouped[carb_col] / bin_width) * bin_width
                grouped = grouped.groupby('bin_left', as_index=False).agg(
                    n=(target, 'size'), median=(target, 'median'),
                    p10=(target, lambda x: x.quantile(.10)),
                    p90=(target, lambda x: x.quantile(.90))
                )
                grouped = grouped.loc[grouped.n >= 25].sort_values('bin_left')
                grouped['bin_center'] = grouped.bin_left + bin_width / 2
                if len(grouped) >= 2:
                    fig.add_trace(go.Scatter(
                        x=grouped.bin_center, y=grouped.p90, mode='lines',
                        line=dict(width=0), hoverinfo='skip', showlegend=False
                    ))
                    fig.add_trace(go.Scatter(
                        x=grouped.bin_center, y=grouped.p10, mode='lines',
                        line=dict(width=0), fill='tonexty',
                        fillcolor='rgba(92,169,255,0.20)',
                        name='Middle 80% of measurements', hoverinfo='skip'
                    ))
                    fig.add_trace(go.Scatter(
                        x=grouped.bin_center, y=grouped['median'], mode='lines+markers',
                        line=dict(color=site_color, width=3),
                        marker=dict(color=site_color, size=7),
                        name=f'{inspect_site} median',
                        customdata=grouped[['n','bin_left']].to_numpy(),
                        hovertemplate='CARB bin: %{customdata[1]:.0f}–' + str(bin_width) +
                                      ' above starting value<br>Backyard median: %{y:.1f}<br>Hours: %{customdata[0]:.0f}<extra></extra>'
                    ))
                    st.caption(f'Each bin spans {bin_width:g} {unit_label} of CARB concentration; only bins with at least 25 matched hours are shown. The shaded band describes variation, not a confidence interval.')
                else:
                    st.warning('Too few populated CARB bins for a trend. Try a wider date range.')
            else:
                sample_size = min(400, len(site_obs))
                dots = site_obs.sample(n=sample_size, random_state=42)
                fig.add_trace(go.Scattergl(
                    x=dots[carb_col], y=dots[target], mode='markers',
                    marker=dict(size=6, color=site_color, opacity=0.65),
                    name=f'{inspect_site}: sampled readings',
                    text=dots.dt_utc.astype(str),
                    hovertemplate='CARB: %{x:.1f}<br>Backyard: %{y:.1f}<br>%{text}<extra></extra>'
                ))
                st.caption(f'Showing {sample_size:,} randomly sampled observations out of {len(site_obs):,}. The full dataset is still used in the statistical analysis.')
            fig.add_trace(go.Scatter(
                x=[0, plot_max], y=[0, plot_max], mode='lines',
                name='Equal readings (y = x)',
                line=dict(color='#D3D9E2', width=2, dash='dash'),
                hoverinfo='skip'
            ))
            fig.update_layout(
                height=550, template='plotly_dark',
                xaxis=dict(title=f'CARB concentration ({unit_label})', rangemode='tozero',
                           range=[0,plot_max], showgrid=True, gridcolor='rgba(255,255,255,0.12)'),
                yaxis=dict(title=f'{inspect_site} concentration ({unit_label})', rangemode='tozero',
                           range=[0,plot_max], showgrid=True, gridcolor='rgba(255,255,255,0.12)'),
                legend=dict(orientation='h', y=1.13, x=0),
                margin=dict(l=50, r=25, t=85, b=45),
                font=dict(size=13)
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption('The dashed line indicates identical CARB and backyard measurements. Values above it mean the backyard reading is higher. Site-specific differences may reflect location, calibration, weather, or sensor placement.')

with patterns:
    st.subheader('Pollution patterns by time')
    d = subset.dropna(subset=[target]).copy()
    if d.empty:
        st.info('No measurements for these filters.')
    else:
        local_dt = d.dt_utc.dt.tz_convert(timezone_choice)
        d['hour'] = local_dt.dt.hour
        d['weekday'] = pd.Categorical(local_dt.dt.day_name(),categories=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'],ordered=True)
        d['month'] = local_dt.dt.month
        c1,c2 = st.columns(2)
        with c1:
            hourly = d.groupby(['site','hour'], observed=True, as_index=False)[target].mean()
            fig = px.line(hourly,x='hour',y=target,color='site',title='Average by hour of day')
            fig.update_layout(yaxis_title=pollutant_label,xaxis_title=f'Hour ({timezone_choice})')
            st.plotly_chart(fig,use_container_width=True)
        with c2:
            weekday = d.groupby(['site','weekday'], observed=True, as_index=False)[target].mean()
            fig = px.line(weekday,x='weekday',y=target,color='site',title='Average by day of week')
            fig.update_layout(yaxis_title=pollutant_label,xaxis_title='')
            st.plotly_chart(fig,use_container_width=True)
        monthly = d.groupby(['site','month'], observed=True, as_index=False)[target].mean()
        fig = px.line(monthly,x='month',y=target,color='site',markers=True,title='Mean by month of year (available dates only)')
        fig.update_xaxes(dtick=1)
        fig.update_layout(yaxis_title=pollutant_label,xaxis_title='Month')
        st.plotly_chart(fig,use_container_width=True)
        st.caption('These are descriptive patterns. Uneven monitoring coverage can affect seasonal or weekday averages.')

with autocorrelation:
    st.subheader('Autocorrelation-aware research diagnostics')
    st.info('We do not remove natural autocorrelation. We measure it and use temporal blocks to estimate the uncertainty of backyard–CARB differences. These methods do NOT retroactively validate or retrain the saved machine-learning models.')
    st.markdown('**1. Observed autocorrelation of matched-hour differences**')
    st.caption('Each lag compares readings exactly that many hours apart. Missing timestamps are not compressed. Correlation near +1 indicates persistence; residual dependence may remain after adjusting for calendar patterns.')
    if valid.empty:
        st.warning('No matched backyard–CARB measurements in the selected dates.')
    else:
        acf_frames = []
        for site, frame in valid.groupby('site'):
            ac = hourly_autocorrelation(frame, 'difference')
            ac['site'] = site
            acf_frames.append(ac)
        if acf_frames:
            acf_table = pd.concat(acf_frames, ignore_index=True)
            fig = px.line(acf_table, x='lag_hours', y='correlation', color='site', markers=True, title='Backyard − CARB difference: exact-hour autocorrelation')
            fig.add_hline(y=0, line_dash='dash', line_color='gray')
            fig.update_layout(xaxis_title='Lag (hours)', yaxis_title='Pearson autocorrelation')
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(acf_table.round(3), hide_index=True, use_container_width=True)
            st.download_button('Download autocorrelation table', acf_table.to_csv(index=False), 'stockton_difference_autocorrelation.csv', 'text/csv')
        st.markdown('**2. Block-bootstrap uncertainty for backyard–CARB differences**')
        block_days = st.select_slider('Calendar-day block length', options=[7, 14, 28], value=14, help='Longer blocks preserve more temporal dependence but can leave fewer independent blocks; compare the results across lengths.')
        @st.cache_data(show_spinner=False)
        def cached_site_bootstrap(differences, days):
            return block_bootstrap_sites(differences, block_days=days, repeats=600, seed=42)
        with st.spinner('Estimating uncertainty with consecutive day blocks...'):
            adjusted = cached_site_bootstrap(valid[['dt_utc','site','difference']], block_days)
        if not adjusted.empty:
            st.caption('Statistic: mean of observed UTC daily matched-hour differences; each observed day contributes equally. Percentile 95% bootstrap intervals are exploratory, conditional on data availability. Confidence intervals do not account for sensor-calibration bias or all seasonal confounding.')
            fig = go.Figure()
            show = adjusted.dropna(subset=['ci_low','ci_high']).copy()
            if not show.empty:
                fig.add_trace(go.Scatter(x=show['mean_daily_difference'], y=show['site'], mode='markers', name='Estimated daily mean', error_x=dict(type='data', symmetric=False, array=(show['ci_high']-show['mean_daily_difference']).clip(lower=0), arrayminus=(show['mean_daily_difference']-show['ci_low']).clip(lower=0))))
                fig.add_vline(x=0, line_dash='dash', line_color='gray')
                fig.update_layout(xaxis_title='Backyard − CARB (' + ('ppb' if target==O3 else 'µg/m³') + ')', yaxis_title='', title='Daily difference with exploratory 95% block-bootstrap intervals')
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(adjusted.round(3), hide_index=True, use_container_width=True)
            st.download_button('Download block-bootstrap results', adjusted.to_csv(index=False), 'stockton_block_bootstrap.csv', 'text/csv')
            st.warning('Do not treat the approximate bootstrap tail areas as publication-ready p-values. Intervals are sensitive to block length and uneven site coverage. Formal site-to-site tests, multiplicity adjustment, and seasonality controls remain future work.')
    st.divider()
    st.markdown('**3. Residual autocorrelation in our saved ML holdout predictions**')
    stored_predictions = load_predictions()
    if stored_predictions.empty or not {'site','target','prediction','model'}.issubset(stored_predictions.columns):
        st.info('Saved test prediction rows are unavailable for residual ACF analysis.')
    else:
        model_names = sorted(stored_predictions.loc[stored_predictions.pollutant_key == target, 'model'].dropna().unique().tolist())
        if model_names:
            checked_model = st.selectbox('Stored prediction model for residual check', model_names, index=model_names.index('HistGradientBoosting') if 'HistGradientBoosting' in model_names else 0)
            residuals = residual_acf(stored_predictions, target, checked_model)
            if not residuals.empty:
                residuals = residuals.loc[residuals.site.isin(selected_sites)]
                fig = px.line(residuals, x='lag_hours', y='correlation', color='site', markers=True, title='Held-out prediction error autocorrelation by site')
                fig.add_hline(y=0, line_dash='dash', line_color='gray')
                fig.update_layout(xaxis_title='Lag (hours)', yaxis_title='Error autocorrelation')
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(residuals.round(3), hide_index=True, use_container_width=True)
                st.caption('This examines errors from the historical saved holdout model. The new ML validation report in the ML Predictions tab was generated by fitting fresh models on multiple chronological windows.')
        else:
            st.info('No saved model predictions available for this pollutant.')
    st.markdown('**Interpretation:** Site-difference inference and ML prediction validation are separate. For the new chronological ML validation results, use the ML Predictions tab. Sensor calibration and additional seasonally representative validation remain necessary.')


with prediction:
    with st.expander('📊 Time-series ML validation — shared cutoff, blocked windows', expanded=False):
        st.markdown('### Chronological model validation on observed Stockton data')
        st.caption('Research evaluation runs: common cutoff 2025-09-30 UTC, three 45-day validation windows, 24-hour excluded gap before each validation window, and a later final holdout. All sites sharing a timestamp stay together.')
        tscv_path = DATA / 'tscv_scores.csv'
        if not tscv_path.exists():
            st.info('The new validation report is not published yet.')
        else:
            tscv = pd.read_csv(tscv_path)
            filtered = tscv.loc[tscv.pollutant == target].copy()
            display_metric = st.selectbox('Validation metric', ['test_R2', 'test_MAE', 'test_RMSE'], key='tscv_metric')
            cv = filtered.loc[filtered.fold != 'Final holdout']
            if not cv.empty:
                fig = px.line(cv, x='fold', y=display_metric, color='model', markers=True,
                              category_orders={'fold':['CV 1','CV 2','CV 3']},
                              title='Earlier validation periods — compare time dependence')
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(filtered[['fold','model','train_R2','test_R2','test_MAE','test_RMSE','train_rows','test_rows']].round(3),
                         use_container_width=True, hide_index=True)
            st.download_button('Download model validation results', filtered.to_csv(index=False),
                               'time_series_validation_scores.csv', 'text/csv')
            holdout = filtered.loc[filtered.fold == 'Final holdout']
            if not holdout.empty:
                st.markdown('**Final holdout (separate from earlier validation folds)**')
                st.dataframe(holdout[['model','test_R2','test_MAE','test_RMSE']].round(3),
                             hide_index=True, use_container_width=True)
            st.warning('The strongest final-window model was identified after exploring these results; it has NOT been independently confirmed on another untouched dataset. Some PM2.5 earlier validation windows have negative R². Do not use the highest R² alone as evidence of broad generalization.')
            st.caption('Models compared: CARB reading used directly, Ridge, HistGradientBoosting on CARB/calendar/site, and HistGradientBoosting with CARB 1h/24h lags and a trailing six-hour mean. The stored live predictor still uses the historical fitted model and does not accept lag inputs.')
            st.caption('Method: each fold re-fits the estimator only on earlier data, excludes the 24 hours before testing, uses identical common clock cutoffs across both pollutants, and evaluates known backyard sites. Source: time_series_validation.py; output: data/tscv_scores.csv.')

    st.subheader('Interactive backyard prediction')
    st.write('Use the previously trained, saved **Histogram Gradient Boosting** models to estimate concentrations for one of the 10 monitored backyards. These are fitted predictions, not regulatory measurements or forecasts.')
    st.info('Date and hour below are interpreted in **UTC** to reproduce the original model training. Select a calendar date and the day of week is derived automatically. The data source uses timestamps ending in Z despite the name `datetime_ca`; please verify original timezone metadata before interpreting local hourly patterns.')
    p_left, p_right = st.columns(2)
    with p_left:
        live_site = st.selectbox('Prediction site', SITE_ORDER, index=0, key='live_site')
        live_pollutant = st.radio('Predict pollutant', ['Ozone (O₃, ppm)', 'PM2.5 (µg/m³)'], horizontal=True, key='live_pollutant')
        predicting_o3 = live_pollutant.startswith('Ozone')
        carb_live = st.number_input('CARB measurement (' + ('ppm' if predicting_o3 else 'µg/m³') + ')', min_value=0.0, max_value=1.0 if predicting_o3 else 2000.0, value=0.030 if predicting_o3 else 12.0, step=0.001 if predicting_o3 else 1.0, format='%.3f' if predicting_o3 else '%.1f', key='carb_live')
    with p_right:
        live_date = st.date_input('Prediction date (UTC)', value=date(2025, 7, 15), key='live_date')
        live_hour = st.slider('Hour of day (UTC)', 0, 23, value=14, key='live_hour')
        live_dt = pd.Timestamp(live_date).tz_localize('UTC') + pd.Timedelta(hours=live_hour)
        st.text(f'Day of week: {live_dt.day_name()}')
        st.text(f'Month: {live_dt.month}  |  Hour: {live_dt.hour:02d}:00 UTC')
    if st.button('Predict backyard concentration', type='primary'):
        model_pollutant = 'O3_ppm' if predicting_o3 else 'PM25_ug_m3'
        try:
            predicted_value, feature_row = predict_live(model_pollutant, live_site, carb_live, live_dt)
        except Exception as exc:
            st.error(f'Prediction could not run: {exc}. Confirm that scikit-learn and joblib are installed and both model files exist in models/.')
        else:
            unit = 'ppm' if predicting_o3 else 'µg/m³'
            a, b, c = st.columns(3)
            a.metric('Predicted backyard', f'{predicted_value:.4f} {unit}' if predicting_o3 else f'{predicted_value:.2f} {unit}')
            b.metric('CARB input', f'{carb_live:.4f} {unit}' if predicting_o3 else f'{carb_live:.2f} {unit}')
            c.metric('Predicted − CARB', f'{predicted_value-carb_live:+.4f} {unit}' if predicting_o3 else f'{predicted_value-carb_live:+.2f} {unit}')
            if predicted_value < 0:
                st.warning('The fitted model returned a negative concentration, which is physically impossible. Treat this estimate as unreliable.')
            st.caption('Ozone is converted from ppm to ppb before prediction, then back to ppm after prediction. All cyclical time features, year, and site identity use the original training pipeline.')
            with st.expander('Show model input features'):
                st.dataframe(feature_row, use_container_width=True, hide_index=True)
                st.caption('CARB is shown in model units (ppb for O₃; µg/m³ for PM2.5).')
    st.divider()
    st.subheader('Historical saved-model evaluation — preliminary')
    st.warning('These are ORIGINAL saved-model results from a single chronological holdout, shown for historical comparison. The newly retrained rolling-origin evaluation and its separate results appear above; it does not retroactively change these historical scores or the live prediction model.')
    predictions = load_predictions()
    scores = load_scores()
    if predictions.empty or scores.empty:
        st.info('Optional files test_predictions.csv and model_comparison.csv are not available in data/.')
    else:
        q = scores.loc[scores.pollutant == ('O3_ppm' if target == O3 else 'PM25_ug_m3')].copy()
        q['Features + model'] = q['features'] + ' • ' + q['model']
        fig = px.bar(q.sort_values('R2'),x='R2',y='Features + model',orientation='h',title='Held-out test R² (higher is better)',hover_data=['MAE','RMSE'])
        fig.update_layout(yaxis_title='',xaxis_title='R²')
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(q[['features','model','MAE','RMSE','R2','train_rows','test_rows']].round(3),hide_index=True,use_container_width=True)
        p = predictions.loc[(predictions.pollutant_key == target) & predictions.site.isin(selected_sites) & (predictions.dt_utc>=lo) & (predictions.dt_utc<hi)].copy()
        available_models = p.model.dropna().unique().tolist()
        if available_models:
            chosen = st.selectbox('Prediction model', available_models, index=available_models.index('HistGradientBoosting') if 'HistGradientBoosting' in available_models else 0)
            p = p.loc[p.model == chosen]
            p['date'] = p.dt_utc.dt.tz_convert(timezone_choice).dt.date
            grp = p.groupby('date',as_index=False)[['target','prediction']].mean()
            fig = px.line(grp.melt(id_vars='date',var_name='Series',value_name='Concentration'),x='date',y='Concentration',color='Series',title='Observed vs predicted — daily means on held-out test data')
            st.plotly_chart(fig,use_container_width=True)
            st.caption('Predictions are from the existing historical ML analysis, not newly generated forecasts. They only cover the held-out test period and previously observed sites.')
        else:
            st.info('No stored test predictions for these filters. Try dates after October 2025.')

with quality:
    st.subheader('Monitoring coverage and missing measurements')
    q = subset.groupby('site',as_index=False).agg(rows=('dt_utc','size'),ozone_present=(O3,'count'),pm25_present=(PM,'count'),first=('dt_utc','min'),last=('dt_utc','max'))
    q['O3 missing %'] = (100*(1-q.ozone_present/q.rows)).round(1)
    q['PM2.5 missing %'] = (100*(1-q.pm25_present/q.rows)).round(1)
    st.dataframe(q,hide_index=True,use_container_width=True)
    st.subheader('Matched hours per backyard site')
    coverage = paired.groupby('site',as_index=False).agg(backyard_records=('dt_utc','size'),matched_ozone=('O3_ppb',lambda s:0), matched_pm25=(PM,lambda s:0))
    counts = paired.assign(ozone_pair=paired[O3].notna() & paired['CARB_O3_ppb'].notna(),pm_pair=paired[PM].notna() & paired['CARB_PM25_ug_m3'].notna()).groupby('site',as_index=False)[['ozone_pair','pm_pair']].sum()
    st.dataframe(counts.rename(columns={'site':'Site','ozone_pair':'Matched O₃ hours','pm_pair':'Matched PM2.5 hours'}),hide_index=True,use_container_width=True)
    st.warning('Check source timestamp semantics: datetime_ca values use a UTC Z suffix. Site02 ozone and sparse Site08 PM2.5 / Site09 ozone require special caution. A site effect cannot be disentangled from sensor-specific bias using one monitor per backyard.')

st.divider()
st.caption('Exploratory dashboard only • No regulatory-grade AQI computation or health alerts • Source locations withheld for privacy • Verify publication permission for research data.')
