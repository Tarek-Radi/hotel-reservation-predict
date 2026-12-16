"""Streamlit demo for the hotel booking notebook's saved ANN."""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'best_model.keras'
CONFIG_PATH = BASE / 'config.json'

# Same categorical encodings and column order as the notebook.
MAPPINGS = {
    'hotel': {'Resort Hotel': 0, 'City Hotel': 1},
    'meal': {'BB': 0, 'FB': 1, 'HB': 2, 'SC': 3, 'Undefined': 4},
    'market_segment': {'Direct': 0, 'Corporate': 1, 'Online TA': 2,
                       'Offline TA/TO': 3, 'Complementary': 4, 'Groups': 5,
                       'Undefined': 6, 'Aviation': 7},
    'distribution_channel': {'Direct': 0, 'Corporate': 1, 'TA/TO': 2,
                             'Undefined': 3, 'GDS': 4},
    'reserved_room_type': {'C': 0, 'A': 1, 'D': 2, 'E': 3, 'G': 4,
                           'F': 5, 'H': 6, 'L': 7, 'B': 8},
    'deposit_type': {'No Deposit': 0, 'Refundable': 1, 'Non Refund': 3},
    'customer_type': {'Transient': 0, 'Contract': 1, 'Transient-Party': 2, 'Group': 3},
}
YEAR_CODES = {2015: 0, 2014: 1, 2016: 2, 2017: 3}
LOG_COLS = ['lead_time', 'arrival_date_week_number', 'arrival_date_day_of_month',
            'agent', 'company', 'adr']
COLUMNS = list(MAPPINGS) + ['year', 'month', 'day', 'lead_time',
    'arrival_date_week_number', 'arrival_date_day_of_month',
    'stays_in_weekend_nights', 'stays_in_week_nights', 'adults', 'children',
    'babies', 'is_repeated_guest', 'previous_cancellations',
    'previous_bookings_not_canceled', 'agent', 'company', 'adr',
    'required_car_parking_spaces', 'total_of_special_requests']

st.set_page_config(page_title='Hotel Booking Prediction', page_icon='🏨', layout='wide')
st.title('Hotel Booking Cancellation Prediction')
st.caption('Machine Learning Project | Artificial Neural Network')
st.warning('Historical demonstration only. The original ANN uses the final reservation status date (data leakage), so its reported accuracy is not a reliable measure of future booking predictions.')

if not MODEL_PATH.is_file():
    st.error('Missing best_model.keras. Download the trained model from Colab and place it beside app.py.')
    st.stop()

config = {}
if CONFIG_PATH.is_file():
    try:
        config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        st.error('config.json could not be read. Export it again from the notebook.')
        st.stop()
columns = config.get('columns', COLUMNS)
if len(columns) != len(COLUMNS) or set(columns) != set(COLUMNS):
    st.error('The exported feature schema differs from the original 26-feature notebook. Check the preprocessing before predicting.')
    st.stop()

@st.cache_resource
def load_ann(path):
    from tensorflow.keras.models import load_model
    return load_model(path, compile=False)

try:
    model = load_ann(str(MODEL_PATH))
except Exception as exc:
    st.error(f'Could not load the ANN: {exc}')
    st.info('Install TensorFlow and use a compatible version with the Colab training environment.')
    st.stop()

if model.input_shape[-1] != len(columns) or model.output_shape[-1] != 1:
    st.error('Model shape does not match the notebook ANN. Expected 26 inputs and one sigmoid output.')
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric('Model', 'ANN')
m2.metric('Recorded test accuracy', f"{float(config['accuracy']):.2%}" if 'accuracy' in config else '99.33%*')
m3.metric('Input features', len(columns))
if 'accuracy' not in config:
    st.caption('*99.33% is the previously recorded notebook result, not a new evaluation of this model file.')

st.divider()
with st.form('booking'):
    st.subheader('Booking details')
    left, right = st.columns(2)
    data = {}
    with left:
        for name, mapping in MAPPINGS.items():
            option = st.selectbox(name.replace('_', ' ').title(), list(mapping))
            data[name] = mapping[option]
        data['lead_time'] = st.number_input('Lead time (days)', min_value=0, value=30)
        data['adults'] = st.number_input('Adults', min_value=0, value=2)
        data['children'] = st.number_input('Children', min_value=0, value=0)
        data['babies'] = st.number_input('Babies', min_value=0, value=0)
    with right:
        data['stays_in_weekend_nights'] = st.number_input('Weekend nights', min_value=0, value=1)
        data['stays_in_week_nights'] = st.number_input('Week nights', min_value=0, value=3)
        data['adr'] = st.number_input('Average daily rate', min_value=0.0, value=100.0)
        data['previous_cancellations'] = st.number_input('Previous cancellations', min_value=0, value=0)
        data['previous_bookings_not_canceled'] = st.number_input('Previous successful bookings', min_value=0, value=0)
        data['is_repeated_guest'] = int(st.checkbox('Repeated guest'))
        data['required_car_parking_spaces'] = st.number_input('Parking spaces', min_value=0, value=0)
        data['total_of_special_requests'] = st.number_input('Special requests', min_value=0, value=0)
        # Direct numeric input preserves the dataset's week-number convention.
        data['arrival_date_week_number'] = st.number_input('Arrival week number', 1, 53, 27)
        data['arrival_date_day_of_month'] = st.number_input('Arrival day of month', 1, 31, 1)
        status_date = st.date_input('Historical final reservation status date', date(2016, 6, 1),
                                   min_value=date(2014, 1, 1), max_value=date(2017, 12, 31))
    with st.expander('Agency details'):
        data['agent'] = st.number_input('Agent ID (0 if none)', min_value=0, value=0)
        data['company'] = st.number_input('Company ID (0 if none)', min_value=0, value=0)
    submitted = st.form_submit_button('Predict cancellation', type='primary', use_container_width=True)

if submitted:
    if data['adults'] + data['children'] + data['babies'] == 0:
        st.error('Enter at least one guest.')
        st.stop()
    data.update(year=YEAR_CODES[status_date.year], month=status_date.month, day=status_date.day)
    for name in LOG_COLS:
        data[name] = np.log1p(data[name])
    inputs = pd.DataFrame([data], columns=columns).to_numpy(dtype=np.float32)
    try:
        probability = float(model.predict(inputs, verbose=0)[0, 0])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Invalid probability returned by the ANN.')
    except Exception as exc:
        st.error(f'Prediction failed: {exc}')
        st.stop()
    st.subheader('Prediction result')
    if probability >= 0.5:
        st.error('Predicted class: Canceled')
    else:
        st.success('Predicted class: Not Canceled')
    a, b = st.columns(2)
    a.metric('Cancellation score', f'{probability:.2%}')
    b.metric('Non-cancellation score', f'{1-probability:.2%}')
    st.progress(probability)
    st.caption('ANN sigmoid output; not a calibrated or prospective cancellation probability.')
