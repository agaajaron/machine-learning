# %% [markdown]
# # Pandas `qcut()`
# 
# This is a notebook for the medium article [All Pandas qcut() you should know for binning numerical data based on sample quantiles](https://bindichen.medium.com/all-pandas-qcut-you-should-know-for-binning-numerical-data-based-on-sample-quantiles-c8b13a8ed844)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)
# 

# %%
import pandas as pd
import numpy as np

# %%
df = pd.DataFrame({'age': [2, 67, 40, 32, 4, 15, 82, 99, 26, 30, 50, 78]})
df

# %%
df.describe()

# %% [markdown]
# ## 1. Discretizing into equal-sized buckets

# %%
df = pd.DataFrame({'age': [2, 67, 40, 32, 4, 15, 82, 99, 26, 30, 50, 78]})

df['age_group'] = pd.qcut(df['age'], 3)

# %%
df

# %%
df['age_group'].value_counts()

# %%
# Take a look at the result
df['age_group']

# %%
df.sort_values('age_group')

# %% [markdown]
# ## 2. Discretizing into buckets with a list of quantiles

# %%
df['age_group'] = pd.qcut(df['age'], [0, .1, .5, 1])
df.sort_values('age_group')

# %%
df.sort_values('age_group')['age_group'].value_counts()

# %%
# Same as pd.qcut(df['age'], 4)
df['age_group'] = pd.qcut(df['age'], [0, .25, .5, .75, 1])

# %%
df

# %%
df['age_group']

# %%
df['age_group'].value_counts()

# %%
df.describe()

# %% [markdown]
# ## 3. Adding custom labels

# %%
labels=['Millennial', 'Gen X', 'Boomer', 'Greatest']
df['age_group'] = pd.qcut(df['age'], [0, .1, 0.3, .6, 1], labels=labels)

# %%
df

# %%
df['age_group']

# %%
df.sort_values('age_group')

# %%
df['age_group'].value_counts().sort_index()

# %% [markdown]
# ## 4. Returning bins with retbins=True

# %%
# It is useful when q is passed as a single number value
result, bins = pd.qcut(
    df['age'], 
    5,                  # A single number value
    retbins=True
)

# %%
bins

# %% [markdown]
# ## 5. Configuring the bin precision with `precision`

# %%
# You may notice all the bin interval values 
# we have made so far have some decimal points, for example
pd.qcut(df['age'], 3)

# %%
# We can set the precision to 0 to avoid any decimal place.
pd.qcut(df['age'], 3, precision=0)

# %%
# for 1 decimal place.
pd.qcut(df['age'], 3, precision=1)

# %%


# %% [markdown]
# ### Thanks for reading
# 
# This is a notebook for the medium article [All Pandas qcut() you should know for binning numerical data based on sample quantiles](https://bindichen.medium.com/all-pandas-qcut-you-should-know-for-binning-numerical-data-based-on-sample-quantiles-c8b13a8ed844)
# 
# Please check out article for instructions

# %%


