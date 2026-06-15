# %% [markdown]
# # Pandas read_csv() tricks
# 
# This is a notebook for the medium article [All the Pandas read_csv() you should know to speed up your data analysis](https://medium.com/@bindiatwork/all-the-pandas-read-csv-you-should-know-to-speed-up-your-data-analysis-1e16fe1039f3)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %% [markdown]
# ### 1. Encoding

# %%
# Create a DataFrame with different encoding
df = pd.DataFrame({'name': 'ä¸€ äºŒ ä¸‰ å››'.split(), 'number': [2, 0, 2, 3]})

df.to_csv('data/data_1.csv', encoding='gb2312', index=False)

# %%
# Read it with default encoding='utf8'
# You should get an error 
pd.read_csv('data/data_1.csv')

# %%
# Read it correctly with encoding='gb2312'
pd.read_csv('data/data_1.csv', encoding='gb2312')

# %% [markdown]
# ### 2. Dealing with headers

# %%
pd.read_csv('data/data_2_no_headers.csv',header=None)

# %%
pd.read_csv('data/data_2.csv',header=1)

# %% [markdown]
# ### 3. Dealing with columns

# %%
pd.read_csv('data/data_2.csv',
            header=1,
            usecols=['product', 'cost'])

# %%
pd.read_csv('data/data_2.csv',
            header=1,
            usecols=[0, 1])

# %% [markdown]
# ### 4. Parsing dateÂ columns

# %%
df = pd.read_csv('data/data_3.csv')
df.info()

# %%
df = pd.read_csv('data/data_3.csv', parse_dates=['date'])
df.info()

# %%
df

# %%
df = pd.read_csv('data/data_4.csv',
                 parse_dates=[['year', 'month', 'day']])
df.info()

# %%
df = pd.read_csv('data/data_4.csv',
                 parse_dates={ 'date': ['year', 'month', 'day']})
df.info()

# %%
df = pd.read_csv('data/data_5.csv',
                 parse_dates={
                     'DoB': ['dob_year', 'dob_month', 'dob_day'],
                     'JoinDate': ['join_year', 'join_month', 'join_day']
                 })
df.info()

# %%
df

# %%
# Customizing a date parser
from datetime import datetime
custom_date_parser = lambda x: datetime.strptime(x, "%Y %m %d %H:%M:%S")

df = pd.read_csv('data/data_6.csv',
                 parse_dates=['date'],
                date_parser=custom_date_parser)
df.info()

# %%
df

# %% [markdown]
# ### 5. Setting data type

# %%
df = pd.read_csv('data/data_7.csv',
                 dtype={
                     'Name': str,
                     'Grade': int
                 })

df.info()

# %%
df

# %% [markdown]
# ### 6. Finding and locating invalid values

# %%
# ValueError: invalid literal for int() with base 10: 'x'
df = pd.read_csv('data/data_8.csv',
                 dtype={
                     'Name': str,
                     'Grade': int
                 })
df.info()

# %%
# Find and locate error
df = pd.read_csv('data/data_8.csv')

is_error = pd.to_numeric(df['Grade'], errors='coerce').isna()

df[is_error]

# %% [markdown]
# ### 7. appending data to csv file

# %%
new_record = pd.DataFrame([['New name', pd.to_datetime('today')]],
                      columns=['Name', 'Date'])

new_record.to_csv('data/existing_data.csv',
              mode='a',
              header=None,
              index=False)

# %% [markdown]
# ### 8. Loading a huge CSV file with chunksize

# %%
# Make up a huge dataset
nums =  100_000 

for name in 'a b c d'.split():
    df = pd.DataFrame({
        'col_1': [1]*nums,
        'col_2': np.random.randint(100, 2000, size=nums)
    })

    df['name'] = name
    df.to_csv('data/big_file.csv',
              mode='a',
              index=False,
              header= name=='a')

# %%
# Loading data by chunks
dfs = pd.read_csv('data/big_file.csv',
                  chunksize=50_000,
                  dtype={
                      'col_1': int,
                      'col_2': int,
                      'name': str
                  })

res_dfs = []
for chunk in dfs:
    res = chunk.groupby('name').col_2.agg(['count', 'sum'])
    res_dfs.append(res)

pd.concat(res_dfs).groupby(level=0).sum()

# %%
# Validate result againt the solution without chunks
pd.read_csv('data/big_file.csv',
              dtype={
                  'col_1': int,
                  'col_2': int,
                  'name': str
              }).groupby('name').col_2.agg(['count', 'sum'])

# %%


# %%


