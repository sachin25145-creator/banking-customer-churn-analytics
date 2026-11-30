import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from analysis import prepare_and_train

st.set_page_config(page_title='European Banking Churn Analytics', page_icon='🏦', layout='wide')
st.title('🏦 Customer Segmentation & Churn Pattern Analytics in European Banking')
st.caption('Interactive analytics dashboard and baseline churn prediction model')

@st.cache_data
def load_data():
    path = Path('data/bank_customers.csv')
    if not path.exists():
        return None
    return pd.read_csv(path)

df = load_data()
if df is None:
    st.warning('Dataset file missing. Run generate_data.py first.')
    st.stop()

with st.sidebar:
    st.header('Filters')
    countries = st.multiselect('Geography', sorted(df.Geography.unique()), default=sorted(df.Geography.unique()))
    genders = st.multiselect('Gender', sorted(df.Gender.unique()), default=sorted(df.Gender.unique()))
    age_range = st.slider('Age range', int(df.Age.min()), int(df.Age.max()), (int(df.Age.min()), int(df.Age.max())))
    status = st.selectbox('Customer status', ['All', 'Churned', 'Retained'])

filtered = df[df.Geography.isin(countries) & df.Gender.isin(genders) & df.Age.between(*age_range)].copy()
if status == 'Churned': filtered = filtered[filtered.Exited == 1]
if status == 'Retained': filtered = filtered[filtered.Exited == 0]

base = df[df.Geography.isin(countries) & df.Gender.isin(genders) & df.Age.between(*age_range)]
total = len(base); churned = int(base.Exited.sum()); retained = total-churned; rate = churned/total if total else 0
c1,c2,c3,c4 = st.columns(4)
c1.metric('Customers', f'{total:,}')
c2.metric('Churned Customers', f'{churned:,}')
c3.metric('Retained Customers', f'{retained:,}')
c4.metric('Churn Rate', f'{rate:.1%}')

st.subheader('Customer Data')
st.dataframe(filtered.head(500), use_container_width=True)

left,right = st.columns(2)
with left:
    st.subheader('Churn Rate by Geography')
    geo = base.groupby('Geography').Exited.mean().reset_index()
    fig,ax=plt.subplots(); sns.barplot(data=geo,x='Geography',y='Exited',ax=ax); ax.set_ylabel('Churn Rate'); ax.set_ylim(0,1); st.pyplot(fig); plt.close(fig)
with right:
    st.subheader('Churn by Age')
    agebins=pd.cut(base.Age,bins=[17,25,35,45,55,65,100],labels=['18-25','26-35','36-45','46-55','56-65','66+'])
    ageplot=base.assign(AgeGroup=agebins).groupby('AgeGroup',observed=False).Exited.mean().reset_index()
    fig,ax=plt.subplots(); sns.barplot(data=ageplot,x='AgeGroup',y='Exited',ax=ax); ax.set_ylabel('Churn Rate'); ax.set_ylim(0,1); st.pyplot(fig); plt.close(fig)

left,right=st.columns(2)
with left:
    st.subheader('Churn by Product Count')
    p=base.groupby('NumOfProducts').Exited.mean().reset_index()
    fig,ax=plt.subplots(); sns.barplot(data=p,x='NumOfProducts',y='Exited',ax=ax); ax.set_ylim(0,1); ax.set_ylabel('Churn Rate'); st.pyplot(fig); plt.close(fig)
with right:
    st.subheader('Active vs Inactive Members')
    e=base.groupby('IsActiveMember').Exited.mean().reset_index(); e['Member Status']=e.IsActiveMember.map({0:'Inactive',1:'Active'})
    fig,ax=plt.subplots(); sns.barplot(data=e,x='Member Status',y='Exited',ax=ax); ax.set_ylim(0,1); ax.set_ylabel('Churn Rate'); st.pyplot(fig); plt.close(fig)

st.subheader('Baseline Machine Learning Model')
if st.button('Train Logistic Regression model'):
    with st.spinner('Training model...'):
        model,metrics=prepare_and_train(df)
    st.success('Model trained using a stratified train/test split.')
    st.table(pd.DataFrame({'Metric':metrics.keys(),'Score':[f'{v:.3f}' for v in metrics.values()]}))
    st.info('This is a baseline model for educational analytics. Dataset is generated for demonstration and is not real banking data.')

st.subheader('Business Recommendations')
st.markdown('''
- Prioritize proactive outreach to customers identified as higher-risk segments.
- Investigate engagement patterns among inactive members.
- Review customer experience and product fit for single-product customers.
- Use age and geography patterns to design and test targeted retention campaigns.
- Monitor churn rate over time and evaluate campaigns with controlled experiments.
''')
st.caption('Demo dataset is synthetic; use verified real data before making business decisions.')
