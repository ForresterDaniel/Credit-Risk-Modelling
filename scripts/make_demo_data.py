import numpy as np, pandas as pd, os
rng = np.random.default_rng(42)
n = 5000

age = rng.integers(18, 75, n)
income = rng.normal(35000, 15000, n).clip(8000, 200000)
loan_amt = rng.normal(8000, 4000, n).clip(500, 50000)
term_m = rng.choice([12, 24, 36, 48, 60], n, p=[0.05, 0.15, 0.4, 0.25, 0.15])
dti = (loan_amt / (income / 12)).clip(0, 5)

logit = -3.0 + 0.9*dti + 0.003*(term_m-12) - 0.00001*income + 0.01*(35-age)
p_default = 1/(1+np.exp(-logit))
defaulted = rng.binomial(1, p_default)

emp_len = rng.choice(['<1y','1-3y','3-5y','5-10y','10y+'], n, p=[0.15,0.25,0.25,0.2,0.15])
region = rng.choice(['N','S','E','W'], n)

df = pd.DataFrame({
    'age': age, 'income': income.round(2), 'loan_amount': loan_amt.round(2),
    'term_months': term_m, 'dti': dti.round(3),
    'employment_length': emp_len, 'region': region, 'defaulted': defaulted
})

os.makedirs('data', exist_ok=True)
df.to_csv('data/synthetic_loans.csv', index=False)
print('? Wrote data/synthetic_loans.csv with', df.shape[0], 'rows.')
