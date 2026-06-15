# %% [markdown]
# # Converting numbers and strings to datetime
# 
# This is a notebook for the medium article [10 tricks for converting numbers and strings to datetime in Pandas](https://bindichen.medium.com/10-tricks-for-converting-numbers-and-strings-to-datetime-in-pandas-82a4645fc23d)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)
# 

# %%
import pandas as pd
import numpy as np

# %% [markdown]
# ## 1. Convert numbers to datetime

# %%
df = pd.DataFrame({'date': [1470195805, 1480195805, 1490195805],
                   'value': [2, 3, 4]})
df

# %%
pd.to_datetime(df['date'], unit='s')

# %%
df['date'].astype('datetime64[s]')

# %%
df = pd.DataFrame({'date': [1470, 1480, 1490],
                   'value': [2, 3, 4]})
df

# %%
pd.to_datetime(df['date'], unit='D')

# %%
df['date'].astype('datetime64[D]')

# %% [markdown]
# ## 2. Converting strings to datetime

# %%
df = pd.DataFrame({'date': ['3/10/2015', '3/11/2015', '3/12/2015'],
                   'value': [2, 3, 4]})
df

# %%
df.dtypes

# %%
pd.to_datetime(df['date'])

# %%
df['date'].astype('datetime64')

# %% [markdown]
# ## 3. Handling day first format

# %%
df = pd.DataFrame({'date': ['3/10/2000', '3/11/2000', '3/12/2000'],
                   'value': [2, 3, 4]})

df['date'] = pd.to_datetime(df['date'], dayfirst=True)
df

# %% [markdown]
# ## 4. Handling custom datetime format 

# %%
df = pd.DataFrame({'date': ['2016-6-10 20:30:0', 
                            '2016-7-1 19:45:30', 
                            '2013-10-12 4:5:1'],
                   'value': [2, 3, 4]})

df['date'] = pd.to_datetime(df['date'], format="%Y-%d-%m %H:%M:%S")
df

# %% [markdown]
# ## 5. Handling invalid value

# %%
df = pd.DataFrame({'date': ['3/10/2000', 'a/11/2000', '3/12/2000'],
                   'value': [2, 3, 4]})
df

# %%
# Getting ParseError
df['date'] = pd.to_datetime(df['date'])

# %%
df['date'] = pd.to_datetime(df['date'], errors='ignore')
df

# %%
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df

# %% [markdown]
# ## 6. Handling missing values

# %%
df = pd.DataFrame({'date': ['3/10/2000', np.nan, '3/12/2000'],
                   'value': [2, 3, 4]})
df

# %%
df['date'].astype('datetime64')

# %%
pd.to_datetime(df['date'])

# %%
df.dtypes

# %%
# replacing NaN
df = pd.DataFrame({'date': ['3/10/2000', np.nan, '3/12/2000'],
                   'value': [2, 3, 4]})

df['date'] = df['date'].fillna('3/11/2000').astype('datetime64[ns]')

# %%
df

# %% [markdown]
# ## 7. Assembling a datetime from multiple columns

# %%
df = pd.DataFrame({'year': [2015, 2016],
                   'month': [2, 3],
                   'day': [4, 5],
                   'hour': [10,11]
                  })
df

# %%
# Create a datetime column from a subset of columns
pd.to_datetime(df[['month','day','year']])

# %%
# Create a datetime column from the entire DataFrame
pd.to_datetime(df)

# %% [markdown]
# ## 8. Converting multiple columns at once

# %%
df = pd.DataFrame({'date_start': ['3/10/2000', '3/11/2000', '3/12/2000'],
                   'date_end': ['3/11/2000', '3/12/2000', '3/13/2000'],
                   'value': [2, 3, 4]})

# %%
df = df.astype({
    'date_start': 'datetime64',
    'date_end': 'datetime64'
})

# %%
df

# %% [markdown]
# ## 9. Parsing a date column when reading a CSV file

# %%
df = pd.read_csv(
    'dataset.csv',
    dtype={
        # datetime64[ns] is not supported
        'value': 'float16'
    },
    parse_dates=['date']
)
df

# %% [markdown]
# ## 10. `astype()` vs. `to_numeric()`

# %%
s = pd.Series(np.arange(1352500101000000000,1420438546000000000,6000000000))

# %%
# %timeit pd.to_datetime(s)

# %%
# %timeit s.astype('datetime64[ns]')

# %%
# %timeit pd.to_datetime(s, unit='ns')

# %%


