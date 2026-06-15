# %% [markdown]
# # Pandas shift()
# 
# This is a notebook for the medium article [All the Pandas shift() you should know for data analysis](https://bindichen.medium.com/all-the-pandas-shift-you-should-know-for-data-analysis-791c1692b5e)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd 
import numpy as np

# %% [markdown]
# ## 1. Shifting with `period`

# %%
df = pd.DataFrame({
    "A": [1, 2, 3, 4, 5],
    "B": [10, 20, 30, 40, 50]
})
df

# %%
df.shift(1)

# %%
df.shift(-1)

# %%
# replacing NaN
df.shift(1, fill_value=0)

# %%
# Shifting horizontally
df.shift(1, axis=1)

# %%
# Shifting horizontally with nagative number
df.shift(-1, axis=1)

# %% [markdown]
# ## 2. Shifting time-series data with `freq`

# %%
df = pd.DataFrame({
        "A": [1, 2, 3, 4, 5],
        "B": [10, 20, 30, 40, 50]
    },  
    index=pd.date_range("2020-01-01", freq='D', periods=5)
)
df

# %%
# This is what happen when call it with periods
df.shift(10)

# %%
# with freq
df.shift(freq='10D')

# %%
# You can do this instead
df.shift(periods=2, freq='D')

# %%
# Axis doesn't do anything
df.shift(freq='2D', axis=1)

# %% [markdown]
# ## 3. A practical example: calculating the difference in consecutive rows

# %%
df = pd.DataFrame({
    "date": pd.date_range("2020-01-01", freq='D', periods=5),
    "sales": [22, 30, 32, 25, 42]
})
df

# %%
df.shift(1)

# %%
df['diff'] = df['sales'] - df.shift(1)['sales']
df

# %% [markdown]
# ## 4. A practical example: calculating the 7 days difference for time-series data

# %%
df = pd.read_csv(
    'data/time_series.csv', 
    parse_dates=['date'], 
    index_col=['date'],
)

# %%
# Notice that the record for â€œ2020â€“01â€“08â€ is missing in the DataFrame.
df

# %%
# There is a record for â€œ2020â€“01â€“08â€
df.shift(freq='7D')

# %%
the_7_days_diff = df['sales'] - df.shift(freq='7D')['sales']
the_7_days_diff.to_frame()

# %%


