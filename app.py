#--------------------             
# Author : Serge Zaugg
# Description : Main streamlit entry point
# run locally : streamlit run stmain.py
#--------------------

import streamlit as st
from streamlit import session_state as ss
import numpy as np
from resources.styles import apply_global_styles

st.set_page_config(layout="wide", initial_sidebar_state="expanded", page_title="ML metrics", page_icon='pics/z_logo_gold.png')
apply_global_styles() # apply custom CSS styles 

# add main title in top bar via CSS 
st.markdown("""
    <div class="app-title">Interactive Guide to Machine Learning Performance Metrics</div>
    """, unsafe_allow_html=True)

st.markdown("""
    <div class="app-label">v1.3.2<br>© 2026 Serge Zaugg</div>
    """, unsafe_allow_html=True)

st.logo(image='pics/z_logo_gold.png', size="large", link="https://github.com/sergezaugg")

# initial value of session state
if 'upar' not in ss:
    ss["upar"] = {
        "col_a" : "#ff9900",
        "col_b" : "#0088ee",
        "dth" : 0.5,
        "N_1" : 1000,
        "mu_1" : 0.20,
        "sigma_1" : 0.20,
        "N_2" : 1000,
        "mu_2" : 0.80,
        "sigma_2" : 0.20,
        }

# make navigation
p0 = st.Page("pages/st_page_00.py", title="Summary")
p1 = st.Page("pages/st_page_01.py", title="Interactive Guide")
p2 = st.Page("pages/st_page_about.py", title="About")

pg = st.navigation([p1, p0, p2])
pg.run()
