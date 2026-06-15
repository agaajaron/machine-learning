# %% [markdown]
# # When to use Pandas transform()
# 
# This is a notebook for the medium article [When to use Pandas transform() function](https://medium.com/@bindiatwork/when-to-use-pandas-transform-function-df8861aa0dcf)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %% [markdown]
# ## 1. Transform values

# %% [markdown]
# ### A function

# %%
df = pd.DataFrame({'A': [1,2,3], 'B': [10,20,30] })
df

# %%
def plus_10(x):
    return x+10

df.transform(plus_10)

# %%
df.transform(lambda x: x+10)

# %% [markdown]
# ### A string function

# %%
df.transform('sqrt')

# %% [markdown]
# ### A list of functions

# %%
df.transform([np.sqrt, np.exp])

# %% [markdown]
# ### A dict of axis labels -> functions

# %%
df.transform({
    'A': np.sqrt,
    'B': np.exp,
})

# %% [markdown]
# ## 2. Combining groupby results

# %%
# a dataset about a restaurant chain
df = pd.DataFrame({
  'restaurant_id': [101,102,103,104,105,106,107],
  'address': ['A','B','C','D', 'E', 'F', 'G'],
  'city': ['London','London','London','Oxford','Oxford', 'Durham', 'Durham'],
  'sales': [10,500,48,12,21,22,14]
})
df

# %% [markdown]
# ### Soluton one: `groupby()`, `apply()`, and `merge()`

# %%
# Step 1: groupby and sum
city_sales = df.groupby('city')['sales'].apply(sum).rename('city_total_sales').reset_index()
city_sales

# %%
# Step 1: The Pandas sum equivalent 
city_sales = df.groupby('city')['sales'].sum().rename('city_total_sales').reset_index()
city_sales

# %%
# Step 2: merge
df_new = pd.merge(df, city_sales, how='left')
df_new

# %%
# Step 3
df_new['pct'] = df_new['sales'] / df_new['city_total_sales']
df_new['pct'] = df_new['pct'].apply(lambda x: format(x, '.2%'))

df_new

# %% [markdown]
# ### Solution 2: `groupby()` and `transform()`

# %%
# Step 1
df['city_total_sales'] = df.groupby('city')['sales'].transform('sum')
df

# %%
# Step 2
df['pct'] = df['sales'] / df['city_total_sales']
df['pct'] = df['pct'].apply(lambda x: format(x, '.2%'))
df

# %% [markdown]
# ## 3. Filtering data

# %%
df[df.groupby('city')['sales'].transform('sum') > 40]

# %% [markdown]
# ## 4. Handling missing values at the group level

# %%
df = pd.DataFrame({
    'name': ['A', 'A', 'B', 'B', 'B', 'C', 'C', 'C'],
    'value': [1, np.nan, np.nan, 2,8,2,np.nan, 3]
})
df

# %%
df.groupby('name')['value'].mean()

# %%
df['value'] = df.groupby('name').transform(lambda x: x.fillna(x.mean()))
df

# %%


