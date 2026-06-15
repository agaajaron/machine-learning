# %% [markdown]
# # Pandas cut()
# 
# This is a notebook for the medium article [All Pandas cut() you should know for transforming numerical data into categorical data](https://bindichen.medium.com/all-pandas-cut-you-should-know-for-transforming-numerical-data-into-categorical-data-1370cf7f4c4f)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %%
df = pd.DataFrame({'age': [2, 67, 40, 32, 4, 15, 82, 99, 26, 30]})

# %%
df

# %% [markdown]
# ## 1. Discretizing into equal-sized bins with `bins=int`

# %%
# Discretize into three equal-sized bins.
df['age_group'] = pd.cut(df['age'], 3)

# %%
df

# %%
df['age_group']

# %% [markdown]
# ## 2. Adding custom bins

# %%
df['age_group'] = pd.cut(df['age'], bins=[0, 12, 19, 61, 100])

# %%
df

# %%
df['age_group']

# %%
# Sort by age_group
df.sort_values('age_group')

# %%
df['age_group'].value_counts().sort_index()

# %% [markdown]
# ## 3. Adding labels to bins

# %%
bins=[0, 12, 19, 61, 100]
labels=['<12', 'Teen', 'Adult', 'Older']

# %%
df['age_group'] = pd.cut(df['age'], bins, labels=labels)
df

# %%
df['age_group']

# %%
df.sort_values('age_group')

# %%
df['age_group'].value_counts().sort_index()

# %% [markdown]
# ## 4. Configuring leftmost edge or rightmost edge with `right=False`

# %%
pd.cut(df['age'], bins=[0, 12, 19, 61, 100], right=False)

# %% [markdown]
# ## 5. Including the lowest value with `include_lowest=True`

# %%
df['age_group'] = pd.cut(df['age'], bins=[2, 12, 19, 61, 100])
df

# %%
df['age_group'] = pd.cut(
    df['age'], 
    bins=[2, 12, 19, 61, 100], 
    include_lowest=True
)
df

# %% [markdown]
# ## 6. Passing an IntervalIndex to bins 
# Passing an IntervalIndex for bins results in those categories exactly. Notice that values not covered by the IntervalIndex are set to NaN. 

# %%
bins = pd.IntervalIndex.from_tuples([(0, 12), (19, 61), (61, 100)])

# %%
bins

# %%
df['age_group'] = pd.cut(df['age'], bins)

# %%
df

# %% [markdown]
# ## 7. Returning bins with `retbins=True`

# %%
# Tt is useful when bins is passed as a single number value
result, bins = pd.cut(
    df['age'], 
    bins=4,     # A single number value
    retbins=True
)

# %%
bins

# %% [markdown]
# ## 8. Creating unordered categories with `ordered=False`
# 
# New in version 1.1.0.
# 
# `ordered=False` will result in unordered categories when labels are passed. This parameter can be used to allow non-unique labels: 
# 

# %%
df['age_group'] = pd.cut(
    df['age'], 
    bins=[0, 12, 19, 61, 100], 
    labels=['<12', 'Teen', 'Adult', 'Older'], 
    ordered=False,
)

# %%
df['age_group']

# %%


