# %% [markdown]
# # Pandas apply() vs transform()
# 
# This is a notebook for the medium article [Difference between apply() and transform() in Pandas](https://medium.com/@bindiatwork/difference-between-apply-and-transform-in-pandas-242e5cf32705)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %% [markdown]
# ## 1 Manipulating values

# %%
df = pd.DataFrame({'A': [1,2,3], 'B': [10,20,30] })

# %%
def plus_10(x):
    return x+10

# %% [markdown]
# #### For the entire DataFrame

# %%
df.apply(plus_10)

# %%
df.transform(plus_10)

# %%
## lambda equivalent
df.apply(lambda x: x+10)

# %%
## lambda equivalent
df.transform(lambda x: x+10)

# %% [markdown]
# #### For a single column

# %%
df['B_ap'] = df['B'].apply(plus_10)
df

# %%
df['B_tr'] = df['B'].transform(plus_10)
df

# %% [markdown]
# ### Difference

# %% [markdown]
# 3 main differences
# 1. `transform()` can take a function, a string function, a list of functions, and a dict. However, `apply()` is only allowed a function.
# 2. `transform()` cannot produce aggregated results
# 3. `apply()` works with multiple Series at a time. However, `transform()` is only allowed to work with a single Series at a time.

# %%
df = pd.DataFrame({'A': [1,2,3], 'B': [10,20,30] })

# %% [markdown]
# **1. `transform()` can takes a function, a string function, a list of functions, and a dict. However, `apply()` is only allowed a function.**

# %%
# A string function
df.transform('sqrt')

# %%
# A list of functions
df.transform([np.sqrt, np.exp])

# %%
# A dict of axis labels -> function
df.transform({
    'A': np.sqrt,
    'B': np.exp,
})

# %% [markdown]
# **2. `transform()` cannot produce aggregated results**

# %%
# This is working for apply()
df.apply(lambda x:x.sum())

# %%
## but getting error with transform()
df.transform(lambda x:x.sum())

# %% [markdown]
# **3. `apply()` works with multiple Series at a time. However, `transform()` is only allowed to work with a single Series at a time.**

# %%
def subtract_two(x):
    return x['B'] - x['A']

# %%
# Working for apply with axis=1
df.apply(subtract_two, axis=1)

# %%
# Getting error when trying the same with transform
df.transform(subtract_two, axis=1)

# %%
# apply() works fine with lambda expression
df.apply(lambda x: x['B'] - x['A'], axis=1)

# %%
# Same error when using lambda expression
df.transform(lambda x: x['B'] - x['A'], axis=1)

# %% [markdown]
# ## 2 In conjunction with groupby()

# %%
df = pd.DataFrame({
    'key': ['a','b','c'] * 3,
    'A': np.arange(9),
    'B': [1,2,3] * 3,
})
df

# %% [markdown]
# 2 differences
# 1. `transform()` returns a Series that has the same length as the input
# 2. `apply()` works with multiple Series at a time. However, `transform()` is only allowed to work with a single Series at a time.

# %% [markdown]
# **1. `transform()` returns a Series that has the same length as the input**

# %%
def group_sum(x):
    return x.sum()

# %%
gr_data_ap = df.groupby('key')['A'].apply(group_sum)
gr_data_ap

# %%
gr_data_tr = df.groupby('key')['A'].transform(group_sum)
gr_data_tr

# %% [markdown]
# **2. `apply()` works with multiple Series at a time. However, `transform()` is only allowed to work with a single Series at a time.**

# %%
def subtract_two(x):
    return x['B'] - x['A']

# %%
df.groupby('key').apply(subtract_two)

# %%
## Getting error
df.groupby('key').transform(subtract_two)

# %% [markdown]
# ## Thanks for reading
# This is a notebook for the medium article [Difference between apply() and transform() in Pandas](https://medium.com/@bindiatwork/difference-between-apply-and-transform-in-pandas-242e5cf32705)
# 
# Please check out article for instructions

# %%


