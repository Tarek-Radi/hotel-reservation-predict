"""Streamlit interface for the hotel cancellation ensemble.
Run: streamlit run app2.py
Place the saved ensemble artifacts beside this file or in models/.
"""
from pathlib import Path
from datetime import date, timedelta
import calendar
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import issparse
from html import escape

ROOT = Path(__file__).resolve().parent
MONTHS = list(calendar.month_name)[1:]
RAW = ['hotel', 'lead_time', 'arrival_date_year', 'arrival_date_month',
       'arrival_date_week_number', 'arrival_date_day_of_month',
       'stays_in_weekend_nights', 'stays_in_week_nights', 'adults', 'children',
       'babies', 'meal', 'country', 'market_segment', 'distribution_channel',
       'is_repeated_guest', 'previous_cancellations', 'previous_bookings_not_canceled',
       'reserved_room_type', 'deposit_type', 'agent', 'company', 'customer_type', 'adr']
CATS = ['hotel', 'arrival_date_month', 'meal', 'country', 'market_segment',
        'distribution_channel', 'reserved_room_type', 'deposit_type', 'agent', 'customer_type']
FALLBACK = {'hotel': ['City Hotel', 'Resort Hotel'], 'meal': ['BB','HB','FB','SC','Undefined'],
            'country': ['Unknown','PRT','GBR','FRA','ESP','DEU','EGY'],
            'market_segment': ['Online TA','Offline TA/TO','Direct','Corporate','Groups','Aviation','Complementary','Undefined'],
            'distribution_channel': ['TA/TO','Direct','Corporate','GDS','Undefined'],
            'reserved_room_type': list('ABCDEFGHLP'), 'deposit_type': ['No Deposit','Non Refund','Refundable'],
            'customer_type': ['Transient','Transient-Party','Contract','Group']}

st.set_page_config(page_title='Hotel Booking Intelligence', page_icon='🏨', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25); border-radius: 14px; padding: 16px;}
.hero {background: linear-gradient(115deg,#122c43,#185a65); color: #fff; padding: 28px 32px; border-radius: 18px; margin-bottom: 22px;}
.snapshot {border:1px solid rgba(128,128,128,.25); border-radius:14px; padding:16px 18px; margin: 10px 0 16px;}
.snapshot h3 {font-size:1.15rem; margin:0 0 6px;}
.snapshot p {margin:4px 0; opacity:.82;}
.stay-strip {display:flex; flex-wrap:wrap; gap:6px; margin:10px 0;}
.stay-day {min-width:48px; padding:7px 5px; border-radius:8px; text-align:center; color:white; font-size:.78rem; line-height:1.35;}
.stay-day b {display:block; font-size:.95rem;}
.snapshot-legend {font-size:.85rem; opacity:.85;}
.hero h1 {font-size: 2rem; margin: 0; color: white;}
.hero p {margin: 8px 0 0; color: #dbeafe;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    import tensorflow as tf
    def locate(*names):
        for folder in (ROOT/'models', ROOT):
            for name in names:
                if (folder/name).is_file():
                    return folder/name
        raise FileNotFoundError('Missing: ' + ' or '.join(names))
    config = json.loads(locate('ensemble_config.json','config.json').read_text(encoding='utf-8'))
    ann = tf.keras.models.load_model(locate('ann_model.keras','hotel_ann_best.keras'), compile=False)
    prep = joblib.load(locate('ann_preprocessor.pkl','ann_preprocessor.joblib'))
    xgb = joblib.load(locate('xgb_pipeline.pkl','xgb_pipeline.joblib'))
    cols = config['input_features']
    if len(cols) != len(set(cols)) or not cols:
        raise ValueError('Invalid feature list in config.json.')
    for obj in (prep, xgb):
        if hasattr(obj, 'feature_names_in_') and list(obj.feature_names_in_) != cols:
            raise ValueError('Saved model and config feature lists do not match.')
    dim = len(prep.get_feature_names_out())
    if dim != ann.input_shape[-1] or dim != config.get('ann_input_dim', dim):
        raise ValueError('ANN and preprocessor input dimensions do not match. Save both from the same run.')
    if list(xgb.classes_) != [0,1]:
        raise ValueError('Expected XGBoost classes [0, 1].')
    w, v, t = map(float, (config['ann_weight'], config['xgb_weight'], config['threshold']))
    if not (0 <= w <= 1 and 0 <= v <= 1 and np.isclose(w+v,1) and 0 <= t <= 1):
        raise ValueError('Invalid ensemble weights or threshold.')
    return ann, prep, xgb, config


def make_features(raw, columns):
    """Reproduce notebook feature engineering; never fit on inference data."""
    missing = set(RAW) - set(raw.columns)
    if missing:
        raise ValueError('Missing CSV columns: ' + ', '.join(sorted(missing)))
    d = raw[RAW].copy()
    if d.empty:
        raise ValueError('No bookings provided.')
    for col in ('agent','company'):
        d[col] = pd.to_numeric(d[col], errors='raise')
        if ((d[col].dropna() < 0) | (d[col].dropna() % 1 != 0)).any():
            raise ValueError(f'{col} must contain nonnegative integer IDs or blanks.')
    d['has_company'] = (d['company'].notna() & d['company'].ne(0)).astype(int)
    d['has_agent'] = (d['agent'].notna() & d['agent'].ne(0)).astype(int)
    d['agent'] = d['agent'].fillna(0).astype(int).astype(str)
    d['country'] = d['country'].fillna('Unknown').replace('', 'Unknown').astype(str)
    d['children'] = d['children'].fillna(0)
    numeric = [c for c in RAW if c not in CATS and c != 'company']
    for col in numeric:
        d[col] = pd.to_numeric(d[col], errors='raise')
        if not np.isfinite(d[col]).all() or (d[col] < 0).any():
            raise ValueError(f'{col} must contain finite nonnegative numbers.')
        if col != 'adr' and (d[col] % 1 != 0).any():
            raise ValueError(f'{col} must contain integers.')
    for col in CATS:
        if d[col].isna().any():
            raise ValueError(f'{col} cannot be empty.')
        d[col] = d[col].astype(str)
    month = d['arrival_date_month'].map(dict(zip(MONTHS, range(1,13))))
    if month.isna().any():
        raise ValueError('Use full English month names, e.g. January.')
    pd.to_datetime(dict(year=d.arrival_date_year, month=month, day=d.arrival_date_day_of_month), errors='raise')
    if not d.arrival_date_week_number.between(1,53).all() or not d.is_repeated_guest.isin([0,1]).all():
        raise ValueError('Week must be 1–53 and repeated guest must be 0 or 1.')
    d['total_guests'] = d.adults + d.children + d.babies
    if (d.total_guests <= 0).any():
        raise ValueError('Every booking must have at least one guest.')
    d['total_nights'] = d.stays_in_week_nights + d.stays_in_weekend_nights
    d['previous_total_bookings'] = d.previous_cancellations + d.previous_bookings_not_canceled
    d['previous_cancellation_rate'] = (d.previous_cancellations / d.previous_total_bookings.replace(0,np.nan)).fillna(0)
    d['has_booking_history'] = (d.previous_total_bookings > 0).astype(int)
    d['estimated_booking_value'] = d.adr * d.total_nights
    d['price_per_guest'] = d.adr / d.total_guests
    d['has_children'] = ((d.children + d.babies) > 0).astype(int)
    d['is_weekend_stay'] = (d.stays_in_weekend_nights > 0).astype(int)
    d['is_family'] = ((d.adults >= 1) & (d.has_children == 1)).astype(int)
    d['month_sin'] = np.sin(2*np.pi*(month-1)/12)
    d['month_cos'] = np.cos(2*np.pi*(month-1)/12)
    missing = set(columns) - set(d.columns)
    if missing:
        raise ValueError('Feature engineering does not cover: ' + ', '.join(sorted(missing)))
    return d[columns]


def predict(raw, artifacts):
    ann, prep, xgb, cfg = artifacts
    features = make_features(raw, cfg['input_features'])
    # Transform in chunks to bound dense ANN memory usage.
    a, b = [], []
    for start in range(0, len(features), 2048):
        chunk = features.iloc[start:start+2048]
        matrix = prep.transform(chunk).astype(np.float32)
        if issparse(matrix):
            matrix = matrix.toarray()
        a.append(ann.predict(matrix, verbose=0).ravel())
        b.append(xgb.predict_proba(chunk)[:,1])
    pa, px = np.concatenate(a), np.concatenate(b)
    score = float(cfg['ann_weight'])*pa + float(cfg['xgb_weight'])*px
    return pd.DataFrame({'ann_score':pa,'xgb_score':px,'cancellation_score':score,
                         'prediction':(score >= float(cfg['threshold'])).astype(int)}, index=raw.index)


def get_options(artifacts):
    opts = FALLBACK.copy()
    prep = artifacts[1]
    try:
        encoder = prep.named_transformers_['cat']['encoder']
        cols = next(cols for name, _, cols in prep.transformers_ if name == 'cat')
        for col, vals in zip(cols, encoder.categories_):
            opts[col] = [str(x) for x in vals]
    except (KeyError, AttributeError, StopIteration, TypeError):
        pass
    return opts


def stay_counts(arrival, nights):
    # Dataset convention verified against original CSV: Sunday/Monday.
    weekend = sum((arrival + timedelta(days=i)).weekday() in (6, 0)
                  for i in range(nights))
    return nights - weekend, weekend


def dataset_week(arrival):
    jan = date(arrival.year, 1, 1)
    return ((arrival - jan).days + (jan.weekday()+1)%7)//7 + 1


def random_booking(opts):
    rng = np.random.default_rng()
    def pick(col, candidates):
        valid = [v for v in candidates if v in opts.get(col, candidates)]
        return str(rng.choice(valid or opts[col]))
    arrival = date(2015,7,1) + timedelta(days=int(rng.integers(0,793)))
    market, channel = [('Direct','Direct'),('Online TA','TA/TO'),
                       ('Offline TA/TO','TA/TO'),('Corporate','Corporate')][int(rng.integers(4))]
    repeat = bool(rng.random() < .25)
    agent = pick('agent',['9','240','1','14','7','6']) if channel == 'TA/TO' else '0'
    return dict(arrival=arrival, nights=int(rng.integers(1,15)),
                hotel=pick('hotel',['City Hotel','Resort Hotel']), lead=int(rng.integers(0,366)),
                adr=float(rng.integers(45,251)), room=pick('reserved_room_type',list('ABCDE')),
                meal=pick('meal',['BB','HB','SC']), deposit=pick('deposit_type',['No Deposit','Non Refund','Refundable']),
                adults=int(rng.integers(1,5)), children=int(rng.integers(0,3)), babies=int(rng.integers(0,2)),
                country=pick('country',['PRT','GBR','FRA','ESP','DEU','ITA','EGY']),
                customer=pick('customer_type',['Transient','Transient-Party','Contract']),
                repeat=repeat, canceled=int(rng.integers(0,4)) if repeat else 0,
                successful=int(rng.integers(1,12)) if repeat else 0,
                market=market, channel=channel, agent=agent, company=channel=='Corporate')



def booking_dashboard(raw, features):
    """Live snapshot of the selected booking, independent of prediction."""
    r = raw.iloc[0]
    f = features.iloc[0]
    arrival = date(int(r.arrival_date_year), MONTHS.index(r.arrival_date_month)+1,
                   int(r.arrival_date_day_of_month))
    nights = int(r.stays_in_week_nights + r.stays_in_weekend_nights)
    guests = int(r.adults+r.children+r.babies)
    past = int(r.previous_cancellations+r.previous_bookings_not_canceled)
    st.subheader('Live booking dashboard')
    st.caption('Updates immediately when you edit a field or generate a random booking.')
    st.markdown(
        f'<div class="snapshot"><h3>{escape(str(r.hotel))} · Room {escape(str(r.reserved_room_type))}</h3>'
        f'<p>{arrival:%d %b %Y} → {arrival+timedelta(days=nights):%d %b %Y}</p>'
        f'<p>{escape(str(r.country))} · {escape(str(r.customer_type))} · {escape(str(r.deposit_type))}</p></div>',
        unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    a.metric('Total guests',guests)
    b.metric('Total nights',nights)
    c.metric('Booking value',f'{float(r.adr)*nights:,.2f}')
    d.metric('Lead time',f'{int(r.lead_time)} days')

    left,right = st.columns(2)
    with left:
        st.markdown('##### Stay calendar')
        st.caption('Each tile represents one night, starting at check-in.')
        tiles=[]
        for i in range(nights):
            day=arrival+timedelta(days=i)
            color='#b46b24' if day.weekday() in (6,0) else '#236b86'
            tiles.append(f'<div class="stay-day" style="background:{color}">{day:%a}<b>{day:%d %b}</b></div>')
        st.markdown('<div class="stay-strip">'+''.join(tiles)+'</div>', unsafe_allow_html=True)
        st.markdown('<div class="snapshot-legend"><span style="color:#236b86">●</span> Weekday &nbsp; <span style="color:#b46b24">●</span> Weekend (training dataset convention)</div>',unsafe_allow_html=True)
        st.caption(f'{int(r.stays_in_week_nights)} weekday nights + {int(r.stays_in_weekend_nights)} weekend nights = {nights} total')
        st.markdown('##### Guest composition')
        st.bar_chart(pd.DataFrame({'Guests':[int(r.adults),int(r.children),int(r.babies)]},index=['Adults','Children','Babies']))
    with right:
        st.markdown('##### Customer history')
        st.bar_chart(pd.DataFrame({'Bookings':[int(r.previous_cancellations),int(r.previous_bookings_not_canceled)]},index=['Canceled','Not canceled']))
        h1,h2=st.columns(2)
        h1.metric('Previous bookings',past)
        h2.metric('Previous cancellation rate',f'{int(r.previous_cancellations)/past:.1%}' if past else 'No history')
        st.markdown('##### Booking price')
        p1,p2=st.columns(2)
        p1.metric('Average daily rate',f'{float(r.adr):,.2f}')
        p2.metric('Daily rate per guest',f'{float(r.adr)/guests:,.2f}')
        st.caption('Estimated booking value = daily rate × nights. Values use the dataset price units.')

    st.markdown('##### Selected booking details')
    overview = {
        'Stay and price': [('Hotel',r.hotel),('Arrival date',str(arrival)),('Booking date',str(arrival-timedelta(days=int(r.lead_time)))),('Check-out',str(arrival+timedelta(days=nights))),('Arrival week',r.arrival_date_week_number),('Room type',r.reserved_room_type),('Meal plan',r.meal),('Lead time',r.lead_time),('Weekday nights',r.stays_in_week_nights),('Weekend nights',r.stays_in_weekend_nights),('Daily rate',r.adr)],
        'Guests and history': [('Adults',r.adults),('Children',r.children),('Babies',r.babies),('Country',r.country),('Customer type',r.customer_type),('Repeated guest','Yes' if r.is_repeated_guest else 'No'),('Previous cancellations',r.previous_cancellations),('Previous non-canceled bookings',r.previous_bookings_not_canceled)],
        'Booking and payment': [('Market segment',r.market_segment),('Distribution channel',r.distribution_channel),('Deposit type',r.deposit_type),('Agent ID',str(r.agent) if r.agent else 'No agent'),('Company recorded','Yes' if r.company else 'No')],
    }
    for panel,(title,items) in zip(st.columns(3),overview.items()):
        with panel:
            st.markdown(f'**{title}**')
            st.dataframe(pd.DataFrame([(k,str(v)) for k,v in items],columns=['Feature','Selected value']),hide_index=True,use_container_width=True)
    with st.expander(f'Engineered model input · {len(features.columns)} features',expanded=False):
        st.caption('Exact feature values passed to both model preprocessors, before encoding and scaling.')
        st.dataframe(pd.DataFrame({'Feature':features.columns,'Value':[str(v) for v in f.values]}),hide_index=True,use_container_width=True)
        st.download_button('Download current model input (CSV)',features.to_csv(index=False),'selected_booking_features.csv','text/csv')


def booking_form(artifacts):
    opts = get_options(artifacts)
    opts.setdefault('agent', ['0','9','240','1','14','7','6'])
    if '0' not in opts['agent']:
        opts['agent'].insert(0,'0')
    def fill_random():
        for key, val in random_booking(opts).items():
            st.session_state['booking_'+key] = val
        st.session_state.pop('booking_result', None)
    if 'booking_arrival' not in st.session_state:
        fill_random()
    def widget_choice(col, label, key):
        return st.selectbox(label, opts[col], key='booking_'+key)
    st.subheader('Booking simulator')
    st.caption('Generate a realistic test booking, edit its details, then run the actual trained ensemble.')
    st.button('🎲 Random Booking', on_click=fill_random, use_container_width=True)
    st.markdown('#### Stay details')
    c1,c2,c3 = st.columns(3)
    with c1:
        hotel = widget_choice('hotel','Hotel type','hotel')
        arrival = st.date_input('Arrival date', min_value=date(2015,1,1), max_value=date(2030,12,31), key='booking_arrival')
        lead = st.number_input('Lead time (days)',0,737,key='booking_lead')
    with c2:
        nights = st.number_input('Total nights',1,69,key='booking_nights')
        weekday, weekend = stay_counts(arrival,nights)
        st.metric('Weekday nights',weekday)
        st.metric('Weekend nights (dataset)',weekend)
    with c3:
        adr = st.number_input('Average daily rate',0.0,510.0,key='booking_adr')
        room = widget_choice('reserved_room_type','Reserved room type','room')
        meal = widget_choice('meal','Meal plan','meal')
    st.caption(f'Booking date: {arrival-timedelta(days=lead)} · Check-out: {arrival+timedelta(days=nights)} · Arrival week: {dataset_week(arrival)}. The training CSV counts Sunday/Monday as weekend nights for its recorded arrival dates.')
    st.markdown('#### Guests and history')
    c1,c2,c3=st.columns(3)
    with c1:
        adults=st.number_input('Adults',1,55,key='booking_adults')
        children=st.number_input('Children',0,10,key='booking_children')
        babies=st.number_input('Babies',0,10,key='booking_babies')
    with c2:
        country=widget_choice('country','Country','country')
        customer=widget_choice('customer_type','Customer type','customer')
        repeat=st.checkbox('Repeated guest',key='booking_repeat')
    with c3:
        canceled=st.number_input('Previous cancellations',0,26,key='booking_canceled')
        successful=st.number_input('Previous non-canceled bookings',0,1000,key='booking_successful')
    st.markdown('#### Booking channel and payment')
    c1,c2,c3=st.columns(3)
    with c1:
        market=widget_choice('market_segment','Market segment','market')
        channel=widget_choice('distribution_channel','Distribution channel','channel')
    with c2:
        deposit=widget_choice('deposit_type','Deposit type','deposit')
        agent=widget_choice('agent','Agent ID (0 = none)','agent')
    with c3:
        company=st.checkbox('Company recorded',key='booking_company')
        st.metric('Total guests',adults+children+babies)
        st.metric('Estimated booking value',f'{adr*nights:,.2f}')
    raw=pd.DataFrame([dict(zip(RAW,[hotel,lead,arrival.year,MONTHS[arrival.month-1],dataset_week(arrival),arrival.day,weekend,weekday,adults,children,babies,meal,country,market,channel,int(repeat),canceled,successful,room,deposit,int(agent),1 if company else 0,customer,adr]))])
    if not repeat and canceled+successful:
        st.info('Booking history exists despite a non-repeated guest flag. This combination occurs in the source dataset; verify the inputs.')
    if not 2015 <= arrival.year <= 2017:
        st.warning('Arrival year is outside the training years (2015–2017). This is an exploratory prediction.')
    try:
        features = make_features(raw, artifacts[3]['input_features'])
    except Exception as exc:
        st.error(f'Invalid booking: {exc}')
        return
    # A prediction belongs to exactly one selected booking. Clear it when inputs change.
    fingerprint = raw.to_json(orient='split',date_format='iso')
    if st.session_state.get('booking_fingerprint') != fingerprint:
        st.session_state.pop('booking_result',None)
        st.session_state['booking_fingerprint'] = fingerprint
    if st.button('Predict cancellation',type='primary',use_container_width=True):
        try:
            st.session_state['booking_result'] = predict(raw,artifacts).iloc[0].to_dict()
        except Exception as exc:
            st.session_state.pop('booking_result',None)
            st.error(f'Prediction failed: {exc}')
    out = st.session_state.get('booking_result')
    if out is not None:
        st.subheader('Prediction result')
        score=float(out['cancellation_score'])
        c1,c2,c3=st.columns(3)
        c1.metric('Cancellation risk score',f'{score:.1%}')
        c2.metric('ANN score',f"{out['ann_score']:.1%}")
        c3.metric('XGBoost score',f"{out['xgb_score']:.1%}")
        st.progress(float(np.clip(score,0,1)))
        if out['prediction']:
            st.warning('Predicted class: Canceled')
        else:
            st.success('Predicted class: Not canceled')
        st.caption(f"Decision threshold: {artifacts[3]['threshold']:.2f}. Score is not a calibrated probability.")
    else:
        st.caption('Run Predict cancellation to score the current booking.')
    st.markdown('---')
    booking_dashboard(raw,features)


def batch_page(artifacts):
    st.subheader('Batch prediction')
    st.caption('Upload raw hotel booking records. Outcome columns, if present, are ignored. Agent and company can be blank.')
    example = pd.DataFrame([dict(zip(RAW,['City Hotel',90,2017,'July',27,1,2,3,2,0,0,'BB','PRT','Online TA','TA/TO',0,0,0,'A','No Deposit',9,None,'Transient',100.0]))])
    st.download_button('Download CSV template',example.to_csv(index=False),'booking_template.csv','text/csv')
    upload = st.file_uploader('Booking CSV',type='csv')
    if upload is not None:
        try:
            raw = pd.read_csv(upload)
            import hashlib
            upload_key = hashlib.sha256(upload.getvalue()).hexdigest()
            if st.session_state.get('batch_upload_key') != upload_key:
                st.session_state.pop('batch_csv', None)
                st.session_state['batch_upload_key'] = upload_key
            st.dataframe(raw.head(10),use_container_width=True)
            if st.button('Predict all bookings',type='primary'):
                with st.spinner('Scoring bookings...'):
                    out = predict(raw,artifacts)
                st.metric('Bookings scored',len(out))
                st.metric('Predicted cancellations',int(out.prediction.sum()))
                combined = raw.copy()
                for col in out.columns:
                    combined[col] = out[col]
                st.session_state['batch_csv'] = combined.to_csv(index=False)
                st.dataframe(combined.head(100),use_container_width=True)
            if 'batch_csv' in st.session_state:
                st.download_button('Download predictions',st.session_state['batch_csv'],'booking_predictions.csv','text/csv')
        except Exception as exc:
            st.error(f'CSV processing failed: {exc}')


def read_report(name):
    for path in (ROOT/'reports'/name,ROOT/name):
        if path.is_file():
            return pd.read_csv(path)
    return None


def performance_page():
    st.subheader('Model performance')
    final = read_report('final_test_results.csv')
    if final is not None and not final.empty:
        row = final.iloc[0]
        cols = st.columns(4)
        for container, key in zip(cols,['Accuracy','ROC-AUC','Recall','F1-score']):
            if key in row:
                container.metric('Test '+key,f'{float(row[key]):.2%}')
        st.dataframe(final,use_container_width=True,hide_index=True)
    else:
        st.info('Save final_test_results.csv in reports/ to display the held-out test results.')
    comp = read_report('model_comparison.csv')
    if comp is None:
        st.info('Save model_comparison.csv in reports/ to display model rankings.')
        return
    st.markdown('#### Validation comparison')
    st.dataframe(comp,use_container_width=True,hide_index=True)
    if 'Model' in comp:
        metrics = [m for m in ['Validation Accuracy','Precision','Recall','F1-score','ROC-AUC','Accuracy Gap','Prediction Time'] if m in comp]
        if metrics:
            metric = st.selectbox('Comparison metric',metrics)
            st.bar_chart(comp.set_index('Model')[metric])
    st.caption('Validation results were used for model selection; held-out test results are reported separately. Timing may include different preprocessing costs.')


def main():
    st.markdown('<div class="hero"><h1>Hotel Booking Intelligence</h1><p>Cancellation prediction · ANN + XGBoost</p></div>',unsafe_allow_html=True)
    page = 'Single prediction'
    st.sidebar.caption('Research prototype · not validated for live hotel operations.')
    if page == 'Model performance':
        performance_page()
        return
    try:
        artifacts = load_artifacts()
    except Exception as exc:
        st.error(f'Cannot load prediction artifacts: {exc}')
        st.code('Save the ensemble artifacts from your notebook: hotel_ann_best.keras, ann_preprocessor.joblib, xgb_pipeline.joblib, ensemble_config.json')
        return
    cfg = artifacts[3]
    st.sidebar.markdown('### Ensemble configuration')
    st.sidebar.write(f"ANN: {cfg['ann_weight']:.0%} | XGBoost: {cfg['xgb_weight']:.0%}")
    st.sidebar.write(f"Threshold: {cfg['threshold']:.2f}")
    if page == 'Single prediction':
        booking_form(artifacts)
    else:
        batch_page(artifacts)

if __name__ == '__main__':
    main()
