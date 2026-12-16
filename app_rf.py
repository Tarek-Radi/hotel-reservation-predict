"""Streamlit demo for the hotel booking notebook's saved Random Forest."""
import json
FEATURES = ['hotel','meal','market_segment','distribution_channel','reserved_room_type','deposit_type','customer_type','arrival_date_month','lead_time','arrival_date_day_of_month','stays_in_weekend_nights','stays_in_week_nights','adults','children','babies','is_repeated_guest','previous_cancellations','previous_bookings_not_canceled','adr','required_car_parking_spaces','total_of_special_requests']
from datetime import date, timedelta
import random

MONTHS = "January February March April May June July August September October November December".split()
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'random_forest.joblib'
CONFIG_PATH = BASE / 'rf_config.json'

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
                           'F': 5, 'H': 6, 'L': 7, 'B': 8, 'P': 9},
    'deposit_type': {'No Deposit': 0, 'Refundable': 1, 'Non Refund': 3},
    'customer_type': {'Transient': 0, 'Contract': 1, 'Transient-Party': 2, 'Group': 3},
}
# User-facing labels only; original dataset codes remain unchanged.
DISPLAY_LABELS = {
    'meal': {'BB': 'Bed and Breakfast', 'FB': 'Full Board',
             'HB': 'Half Board', 'SC': 'Self Catering',
             'Undefined': 'Not Specified'},
    'market_segment': {'Online TA': 'Online Travel Agency',
                       'Offline TA/TO': 'Offline Travel Agency or Tour Operator',
                       'Complementary': 'Complimentary Booking',
                       'Undefined': 'Not Specified'},
    'distribution_channel': {'TA/TO': 'Travel Agency or Tour Operator',
                             'GDS': 'Global Distribution System',
                             'Undefined': 'Not Specified'},
    'reserved_room_type': {code: f'Room Type {code}' for code in MAPPINGS['reserved_room_type']},
    'deposit_type': {'Non Refund': 'Non-Refundable Deposit',
                     'Refundable': 'Refundable Deposit'},
    'customer_type': {'Transient': 'Individual Booking',
                      'Transient-Party': 'Individual Booking Linked to Other Bookings',
                      'Contract': 'Contract Booking', 'Group': 'Group Booking'},
}

COLUMNS = FEATURES

st.set_page_config(page_title='Hotel Booking Prediction', page_icon='🏨', layout='wide')
st.title('Hotel Booking Cancellation Prediction')
st.caption('Machine Learning Project | Booking-time Random Forest')
st.warning('Research demo trained on historical bookings. Modern dates are supported, but performance on current bookings has not been validated. Quoted rate, deposit, parking and requests are assumed known at booking time.')

if not MODEL_PATH.is_file():
    st.error('Missing random_forest.joblib. Run the Random Forest training and save cells in the updated notebook first.')
    st.stop()

config = {}
if CONFIG_PATH.is_file():
    try:
        config = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        st.error('rf_config.json could not be read. Export it again from the notebook.')
        st.stop()
if config.get('schema_version') != 2:
    st.error('Old model configuration detected. Run the updated notebook and save the new model and config.')
    st.stop()
columns = config['columns']
if len(columns) != len(COLUMNS) or set(columns) != set(COLUMNS):
    st.error('The exported feature schema differs from the new booking-time feature schema. Check the preprocessing before predicting.')
    st.stop()

@st.cache_resource
def load_rf(path, modified_time):
    import joblib
    return joblib.load(path)

try:
    model = load_rf(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except Exception as exc:
    st.error(f'Could not load the Random Forest: {exc}')
    st.info('Install scikit-learn and joblib using the same scikit-learn version as training.')
    st.stop()

if (model.n_features_in_ != len(columns) or set(model.classes_) != {0, 1}
        or set(getattr(model, "feature_names_in_", columns)) != set(columns)):
    st.error('Model shape does not match the notebook Random Forest. Expected booking-time inputs and binary classes.')
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric('Model', 'Random Forest')
m2.metric('Recorded test accuracy', f"{float(config['accuracy']):.2%}" if 'accuracy' in config else 'Not evaluated')
m3.metric('Input features', len(columns))
if 'roc_auc' in config: st.caption(f"Historical temporal test ROC-AUC: {config['roc_auc']:.3f} | Test starts: {config['test_start']}")
if 'accuracy' not in config:
    st.caption('Export rf_config.json to display the recorded test accuracy.')

def stay_nights(arrival, total):
    weekend = sum((arrival + timedelta(days=i)).weekday() >= 5 for i in range(total))
    return weekend, total - weekend


def random_booking():
    # Generate a future arrival date.
    arrival = date.today() + timedelta(days=random.randint(0, 180))
    total = random.randint(1, 14)
    lead = (arrival - date.today()).days
    repeated = random.random() < 0.15
    channel = random.choice(['Direct', 'Corporate', 'TA/TO', 'GDS'])
    segment = {'Direct': 'Direct', 'Corporate': 'Corporate',
               'TA/TO': random.choice(['Online TA', 'Offline TA/TO']),
               'GDS': 'Offline TA/TO'}[channel]
    values = {name: random.choice(list(mapping)) for name, mapping in MAPPINGS.items()}
    values.update(market_segment=segment, distribution_channel=channel,
                  arrival=arrival, total_nights=total,
                  adults=random.randint(1, 3), children=random.randint(0, 2),
                  babies=random.randint(0, 1), adr=float(random.randint(40, 250)),
                  is_repeated_guest=repeated,
                  previous_cancellations=random.randint(0, 2) if repeated else 0,
                  previous_bookings_not_canceled=random.randint(1, 5) if repeated else 0,
                  required_car_parking_spaces=random.randint(0, 1),
                  total_of_special_requests=random.randint(0, 4),
                  )
    st.session_state.update(values)


st.divider()
st.button('Generate Random Booking', on_click=random_booking, use_container_width=True)
st.caption('Generate a synthetic booking, then edit any field and predict. The booking summary updates automatically. Weekend nights are Saturday and Sunday.')
st.subheader('Booking details')
left, right = st.columns(2)
data = {}
with left:
    for name, mapping in MAPPINGS.items():
        option = st.selectbox(
            name.replace('_', ' ').title(), list(mapping), key=name,
            format_func=lambda code, labels=DISPLAY_LABELS.get(name, {}): labels.get(code, code)
        )
        data[name] = option
    data['adults'] = st.number_input('Adults', min_value=1, value=2, key='adults')
    data['children'] = st.number_input('Children', min_value=0, value=0, key='children')
    data['babies'] = st.number_input('Babies', min_value=0, value=0, key='babies')
with right:
    arrival = st.date_input('Check-in date', date.today() + timedelta(days=30), min_value=date.today(), max_value=date.today() + timedelta(days=730), key='arrival')
    total = st.number_input('Total nights', min_value=1, max_value=365, value=4, key='total_nights')
    data['adr'] = st.number_input('Average daily rate', min_value=0.0, value=100.0, key='adr')
    data['previous_cancellations'] = st.number_input('Previous cancellations', min_value=0, value=0, key='previous_cancellations')
    data['previous_bookings_not_canceled'] = st.number_input('Previous successful bookings', min_value=0, value=0, key='previous_bookings_not_canceled')
    data['is_repeated_guest'] = int(st.checkbox('Repeated guest', key='is_repeated_guest'))
    data['required_car_parking_spaces'] = st.number_input('Parking spaces', min_value=0, value=0, key='required_car_parking_spaces')
    data['total_of_special_requests'] = st.number_input('Special requests', min_value=0, value=0, key='total_of_special_requests')
weekend, weekday = stay_nights(arrival, total)
checkout = arrival + timedelta(days=total)
booking_date = date.today()
data['lead_time'] = (arrival - booking_date).days

st.divider()
st.subheader('Booking summary')
with st.container(border=True):
    checkin_col, checkout_col, booked_col = st.columns(3)
    checkin_col.metric('Check-in', arrival.strftime('%d %b %Y'))
    checkin_col.caption(arrival.strftime('%A'))
    checkout_col.metric('Check-out', checkout.strftime('%d %b %Y'))
    checkout_col.caption(checkout.strftime('%A'))
    booked_col.metric('Booking made on', booking_date.strftime('%d %b %Y'))
    booked_col.caption(booking_date.strftime('%A'))
    st.divider()
    a, b, c = st.columns(3)
    a.metric('Total nights', total)
    b.metric('Weekend nights', weekend)
    c.metric('Weekday nights', weekday)
    st.caption(f'{total + 1} calendar days including check-in and check-out. Weekend: Saturday and Sunday. Booked {data["lead_time"]} days before arrival.')

submitted = st.button('Predict cancellation', type='primary', use_container_width=True)
data.update(stays_in_weekend_nights=weekend, stays_in_week_nights=weekday,
            arrival_date_month=MONTHS[arrival.month - 1],
            arrival_date_day_of_month=arrival.day)

if submitted:
    inputs = pd.DataFrame([data], columns=list(getattr(model, 'feature_names_in_', columns)))
    try:
        probability = float(model.predict_proba(inputs)[0, list(model.classes_).index(1)])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Invalid probability returned by the Random Forest.')
    except Exception as exc:
        st.error(f'Prediction failed: {exc}')
        st.stop()
    st.subheader('Prediction result')
    if int(model.predict(inputs)[0]) == 1:
        st.error('Predicted class: Canceled')
    else:
        st.success('Predicted class: Not Canceled')
    a, b = st.columns(2)
    a.metric('Cancellation score', f'{probability:.2%}')
    b.metric('Non-cancellation score', f'{1-probability:.2%}')
    st.progress(probability)
    st.caption('Random Forest score; not a calibrated probability. Historical evaluation does not establish current performance.')
