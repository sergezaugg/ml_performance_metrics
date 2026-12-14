# Interactive Guide to Machine Learning Performance Metrics

[![Python package tests](https://github.com/sergezaugg/ml_performance_metrics/actions/workflows/streamlit_smoke_test.yml/badge.svg)](https://github.com/sergezaugg/ml_performance_metrics/actions/workflows/streamlit_smoke_test.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
[![GitHub tag](https://img.shields.io/github/v/tag/sergezaugg/ml_performance_metrics)](https://github.com/sergezaugg/ml_performance_metrics/tags)
![License](https://img.shields.io/badge/license-MIT-green)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ml-performance-metrics.streamlit.app/)

**SUMMARY**

In applied machine learning we must measure the predictive performance of models.
Many performance metric exist but their practical interpretation is not trivial.
The tool simulates the predicted score returned by a model for two classes.
The score can be manually tuned to assess many relevant scenarios (balanced vs unbalanced classes, good vs bad separation).
The score is graphically shown and a decision threshold can be manually adjusted.

**DEPENDENCIES**
* Developed under Python 3.12
* First make a venv, then:
* pip install --upgrade -r requirements.txt

**USAGE**
* Clone or download the repo
* Go to the repo's root dir
* To start the Streamlit dashboard do ```streamlit run stmain.py```



