import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title='Prediksi Kualitas Wine', page_icon='🍷', layout='centered')

@st.cache_resource
def load_artefak():
    model  = joblib.load('regresi_berganda.pkl')
    scaler = joblib.load('scaler.pkl')
    fitur  = joblib.load('fitur.pkl')
    return model, scaler, fitur

model, scaler, FITUR = load_artefak()

st.title('🍷 Prediksi Kualitas Wine')
st.markdown('Masukkan nilai fitur di sidebar, lalu klik **Prediksi**.')
st.divider()

panduan = {
    'alcohol':          (8.0,  15.0,  10.5),
    'density':          (0.987, 1.039, 0.994),
    'volatile_acidity': (0.08,  1.58,  0.34),
    'chlorides':        (0.009, 0.611, 0.056),
}

st.sidebar.header('Input Fitur')
input_user = {}
for f in FITUR:
    mn, mx, val = panduan.get(f, (0.0, 100.0, 0.0))
    input_user[f] = st.sidebar.number_input(f'{f}  (min={mn}, max={mx})', min_value=mn, max_value=mx, value=val, step=0.001, format='%.3f')

if st.sidebar.button('Prediksi', type='primary', use_container_width=True):
    try:
        nilai = pd.DataFrame([[input_user[f] for f in FITUR]], columns=FITUR)
        nilai_sc = scaler.transform(nilai)
        pred = model.predict(nilai_sc)[0]
        st.success(f'Prediksi Kualitas Wine: **{pred:.2f}** (skala 3–9)')
        st.subheader('Input yang Digunakan')
        st.dataframe(pd.DataFrame([input_user]), use_container_width=True)
        st.subheader('Koefisien Model')
        df_koef = pd.DataFrame({'Fitur': FITUR, 'Koefisien': model.coef_.round(4)})
        st.dataframe(df_koef, use_container_width=True, hide_index=True)
        st.caption(f'Intercept (β₀) = {model.intercept_:.4f}')
    except Exception as e:
        st.error(f'Terjadi error: {e}')
else:
    st.info('Isi nilai fitur di sidebar, lalu klik tombol Prediksi.')

st.divider()
st.caption('Prediksi Wine Quality — PPKD Jakarta Selatan | Kejuruan Data Analyst')
