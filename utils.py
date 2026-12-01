#--------------------             
# Author : Serge Zaugg
# Description : Streamlit function and fragments are here
#--------------------

import streamlit as st
# import plotly.express as px
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, accuracy_score, confusion_matrix, f1_score
from streamlit import session_state as ss
import altair as alt

def update_ss(kname, ssname):
    """
    description : helper callback fun to implement statefull apps
    kname : key name of widget
    ssname : key name of variable in session state (ss)
    """
    ss["upar"][ssname] = ss[kname]      


@st.cache_data
def make_one_class_data(N, mu, sigma, class_name):
    sigma2 = sigma**2
    a = mu*(mu*(1-mu)/sigma2 - 1)
    b = a*(1-mu)/mu
    vals = np.random.beta(a = a, b = b, size = N) 
    df = pd.DataFrame({"proba_score":vals})
    df['class'] = class_name
    return(df)


@st.cache_data
def make_df(N_1, N_2, mu_1, mu_2, sigma_1, sigma_2):
    class_name_1 = "Negative"
    class_name_2 = "Positive"
    df = pd.concat([
        make_one_class_data(N_1, mu_1, sigma_1, class_name_1) ,
        make_one_class_data(N_2, mu_2, sigma_2, class_name_2) 
        ])
    df['jitter'] = np.random.uniform(size=N_1+N_2)
    df.loc[df['class'] == class_name_1, 'jitter'] += 1
    return(df)


@st.cache_data
def make_fig(df, dot_colors):

    # Scatter plot
    scatter = (
        alt.Chart(df)
        .mark_circle(size=16)
        .encode(
            x=alt.X(
                'proba_score:Q',
                title='Score',
                scale=alt.Scale(domain=[-0.005, 1.005], nice=False, zero=False),
                axis=alt.Axis(
                    values=[i / 10 for i in range(11)],
                    format='.1f',
                    grid=False,
                    domain=True,
                    domainColor='white',
                    domainWidth=2,
                    tickColor='white',
                    labelFontSize=25,
                    titleFontSize=25
                )
            ),
            y=alt.Y(
                'jitter:Q',
                title=None,
                scale=alt.Scale(domain=[-0.035,  2.035], nice=False, zero=False),
                axis=alt.Axis(
                    labels=False,
                    ticks=False,
                    grid=False,
                    domain=True,
                    domainColor='white',
                    domainWidth=2
                )
            ),
            color=alt.Color(
                'class:N',
                scale=alt.Scale(range=dot_colors),
                legend=None
            )
        )
        .properties(
            width=800,
            height=250,
        )
    )

    return (scatter)

def make_fig_formats(fig):
    fig = (
        fig.properties(
            padding={
                "left": 13,
                "right": 13,
                "top": 5,
                "bottom": 5
            }
        )
        .configure_view(
            stroke='white',
            strokeWidth=2
        )
    )
    return fig



@st.cache_data
def get_metrics_thld_free(df):
    rauc_val = roc_auc_score(y_true = df['class'], y_score = df['proba_score'])
    avep_val = average_precision_score(y_true = df['class'], y_score = df['proba_score'], pos_label='Positive')
    # convert to nicely formatted string
    rauc_val = "{:.2f}".format(round(rauc_val,2)) 
    avep_val = "{:.2f}".format(round(avep_val,2))
    # combine
    resu = {"ROC-AUC" : rauc_val,  "Average Precision" : avep_val}
    return(resu)                         


@st.cache_data
def get_performance_metrics(df, thld):
    # precision and recall
    y_tru = df['class']=='Positive'
    y_pre = df['proba_score'] > thld 
    precis_val = precision_score(y_true = y_tru, y_pred = y_pre)
    npv_val = precision_score(y_true = np.logical_not(y_tru), y_pred = np.logical_not(y_pre))
    recall_val = recall_score(y_true = y_tru, y_pred = y_pre) 
    accura_val = accuracy_score(y_true = y_tru, y_pred = y_pre)
    specif_val = recall_score(y_true = np.logical_not(y_tru), y_pred = np.logical_not(y_pre)) 
    confmat_val = confusion_matrix(y_tru, y_pre)
    f1_val      = f1_score(y_true = y_tru, y_pred = y_pre)
    # convert to nicely formatted string
    precis_val = "{:.2f}".format(np.round(precis_val,2)) 
    npv_val = "{:.2f}".format(np.round(npv_val,2)) 
    recall_val = "{:.2f}".format(np.round(recall_val,2))
    accuracy_val = "{:.2f}".format(np.round(accura_val,2))
    specificity_val = "{:.2f}".format(np.round(specif_val,2))
    f1_val = "{:.2f}".format(np.round(f1_val,2))
    # combine
    resu = {"Precision" : precis_val , "NPV" : npv_val, "Recall" : recall_val, "Accuracy" : accuracy_val , 
        "Specificity" : specificity_val, "Confusion matrix" : confmat_val, "F1 score" : f1_val}
    return(resu)                 


@st.cache_data
def show_tf_metrics(df_free):
    st.text("Threshold-free metrics")
    st.metric("ROC-AUC", df_free["ROC-AUC"], border=True)
    st.metric("Average Precision", df_free["Average Precision"], border=True)

@st.cache_data
def show_confusion_matrix(df_thld):
    tn_val = df_thld["Confusion matrix"][0,0]
    fp_val = df_thld["Confusion matrix"][0,1]
    fn_val = df_thld["Confusion matrix"][1,0]
    tp_val = df_thld["Confusion matrix"][1,1]
    st.text("Confusion Matrix (CM)") 
    col1, col2, = st.columns([0.2, 0.2])
    col1.metric("TN", tn_val, border=True, help = "Negatives below threshold")
    col1.metric("FN", fn_val, border=True, help = "Positives below threshold")
    col2.metric("FP", fp_val, border=True, help = "Negatives above threshold")
    col2.metric("TP", tp_val, border=True, help = "Positives above threshold") 

@st.cache_data
def show_metrics(df_thld):
    col2, col3, col4 = st.columns([0.4, 0.4, 0.4])
    col2.text("CM Per-rows metrics")
    col2.metric("Specificity", df_thld['Specificity'], border=True, help = "TN / (TN+FP)") 
    col2.metric("Sensitivity (Recall)", df_thld['Recall'], border=True, help = "TP / (TP+FN)") 
    col3.text("CM Per-columns metrics")
    col3.metric("NPV", df_thld['NPV'], border=True, help = "TN / (TN+FN)")
    col3.metric("PPV (Precision)", df_thld['Precision'], border=True, help = "TP / (TP+FP)")
    col4.text("CM metrics")
    col4.metric("Accuracy", df_thld['Accuracy'], border=True, help = "(TP+TN) / (TP+TN+FP+FN)") 
    col4.metric("F1 score", df_thld['F1 score'], border=True, help = "2*[(prec*reca)/(prec+reca)]") 


if __name__ == '__main__':
    # test 
    mu_1 = 0.03
    sigma_1 = 0.20
    aaa = make_one_class_data(5000, mu_1, sigma_1, "aaa")
    [aaa['proba_score'].mean().round(2), mu_1]
    [aaa['proba_score'].std().round(2), sigma_1]




