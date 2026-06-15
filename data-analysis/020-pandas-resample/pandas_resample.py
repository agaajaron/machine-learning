# %% [markdown]
# # Pandas resample
# 
# This is a notebook for the medium article [Pandas resample() tricks you should know for manipulating time-series data](https://bindichen.medium.com/pandas-resample-tricks-you-should-know-for-manipulating-time-series-data-7e9643a7e7f3)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd 
import numpy as np

# %% [markdown]
# ## 1. Downsampling and performing aggregation

# %%
df_sales = pd.read_csv(
    'data/sales_data.csv', 
    parse_dates=['date'], 
    index_col=['date']
)

df_sales

# %%
## Downsampling to 2 hour
df_sales.resample('2H').sum()

# %%
## Performing multiple aggregations
df_sales.resample('2H').agg(['min','max', 'sum'])

# %% [markdown]
# ## 2. Downsampling with a custom base

# %%
df_sales.resample('2H', base=1).sum()

# %% [markdown]
# ## 3. Upsampling and filling values

# %%
# make up a dataset
df = pd.DataFrame(
    { 'value': [1, 2, 3] }, 
    index=pd.period_range(
        '2012-01-01',
         freq='A',
         periods=3
    )
)
df

# %%
# df.resample('Q').asfreq()
df.resample('Q').ffill()

# %%
# df.resample('Q').asfreq()
df.resample('Q').bfill()

# %% [markdown]
# ## 4. A practical example: filling values

# %%
# load sales
df_sales = pd.read_csv('data/sales.csv', parse_dates=['date'], index_col=['date'])
df_sales

# %%
# load price
df_price = pd.read_csv('data/price.csv', parse_dates=['date'], index_col=['date'])
df_price

# %%
df_price = df_price.resample('M').ffill()
df_price

# %%
df = pd.concat([df_sales, df_price], axis = 1)
df['total_sales'] = df['num_sold'] * df['price']
df

# %%


