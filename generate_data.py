import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
n = 10000
geography = rng.choice(['France', 'Germany', 'Spain'], n, p=[0.5, 0.25, 0.25])
age = np.clip(rng.normal(39, 10, n), 18, 92).astype(int)
tenure = rng.integers(0, 11, n)
products = rng.choice([1, 2, 3, 4], n, p=[0.5, 0.45, 0.04, 0.01])
balance = np.maximum(0, rng.normal(76000, 62000, n)).round(2)
credit_score = np.clip(rng.normal(650, 95, n), 300, 850).astype(int)
salary = np.maximum(10000, rng.normal(100000, 50000, n)).round(2)
gender = rng.choice(['Male', 'Female'], n)
active = rng.choice([0, 1], n, p=[0.48, 0.52])
card = rng.choice([0, 1], n, p=[0.3, 0.7])
logit = -2.4 + 0.045*(age-40) + 0.75*(geography=='Germany') + 0.55*(products==1) + 0.8*(products>=3) + 0.85*(active==0) - 0.035*tenure + 0.15*(credit_score<500)
prob = 1/(1+np.exp(-logit))
exited = rng.binomial(1, prob)
df = pd.DataFrame({'CustomerId': np.arange(100000, 100000+n), 'CreditScore': credit_score, 'Geography': geography, 'Gender': gender, 'Age': age, 'Tenure': tenure, 'Balance': balance, 'NumOfProducts': products, 'HasCrCard': card, 'IsActiveMember': active, 'EstimatedSalary': salary, 'Exited': exited})
Path('data').mkdir(exist_ok=True)
df.to_csv('data/bank_customers.csv', index=False)
print(f'Generated {len(df)} records at data/bank_customers.csv')
