import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt


st.title("Analysis des Articls Scientifiques Sur IA")
st.sidebar.title("Analysis des Articls Scientifiques Sur IA")
st.markdown("This Application is a streamlit Dashboard to analyze scientifics articles 🐦🐦🐦")
st.sidebar.markdown("This Application is a streamlit Dashboard to analyze scientifics articles 🐦🐦🐦")

DATA_URL = ("./data/arxiv_papers.csv")

@st.cache(persist = True)   # so it will cached the data for no reloding data again and again

def load_data():
    data_matrix = pd.read_csv(DATA_URL)
    data_matrix['published'] = pd.to_datetime(data_matrix['published'])

    return data_matrix

df = load_data()

st.sidebar.subheader("Show random articles")
random_Article = st.sidebar.radio("Type", ("Deep Learning", 'Machine Learning', 'negative'))
st.sidebar.markdown(df.query('airline_sentiment == @random_tweet')[["text"]].sample(n=1).iat[0, 0])
