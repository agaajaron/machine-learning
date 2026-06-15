# %% [markdown]
# # Pandas `loc` and `iloc` for selecting data
# 
# This is a notebook for the medium article [How to use `loc` and `iloc` for selecting data in Pandas](https://bindichen.medium.com/how-to-use-loc-and-iloc-for-selecting-data-in-pandas-bd09cb4c3d79)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd

# %%
df = pd.read_csv('data/data.csv', index_col=['Day'])
df

# %% [markdown]
# ## 1. Differences between loc andÂ iloc
# 
# The main distinction between `loc` and `iloc` is:
# * `loc` is label-based, which means that you have to specify rows and columns based on their row and column labels.Â 
# * `iloc` is integer position-based, so you have to specify rows and columns by their integer position values (0-based integer position).

# %% [markdown]
# ## 2. Selecting via a single value 

# %% [markdown]
# To get Fridays' temperature

# %%
# Pass label to `loc`
df.loc['Fri', 'Temperature']

# %%
# The equivalent `iloc` statement should take row number 4 and column number 1
df.iloc[4, 1]

# %% [markdown]
# Use `:` to return all data

# %%
# To get all rows
df.loc[:, 'Temperature']

# %%
# The equivalent `iloc` statement
df.iloc[:, 1]

# %%
# To get all columns
df.loc['Fri', :]

# %%
# The equivalent `iloc` statement
df.iloc[4, :]

# %% [markdown]
# ## 3. Selecting via a list of values

# %%
# Multiple rows
df.loc[['Thu', 'Fri'], 'Temperature']

# %%
# Multiple columns
df.loc['Fri', ['Temperature', 'Wind']]

# %%
# Multiple rows using iloc
df.iloc[[3, 4], 1]

# %%
# Multiple columns using iloc
df.iloc[4, [1, 2]]

# %%
# Multiple rows and columns
rows = ['Thu', 'Fri']
cols=['Temperature','Wind']

df.loc[rows, cols]

# %%
# the equivalent iloc statement
rows = [3, 4]
cols = [1, 2]
df.iloc[rows, cols]

# %% [markdown]
# ## 4. Selecting a range of data via slice

# %% [markdown]
# For loc, we can use the syntax `A:B` to select data from label `A` to label `B` (Both `A` and `B` are included):

# %%
# Slicing column labels
rows=['Thu', 'Fri']
df.loc[rows, 'Temperature':'Humidity' ]

# %%
# Slicing row labels
cols = ['Temperature', 'Wind']
df.loc['Mon':'Thu', cols]

# %% [markdown]
# We can use the syntax `A:B:S` to select data from label `A` to label `B` with step size `S` (Both `A` and `B` are included):

# %%
# Slicing with step
df.loc['Mon':'Fri':2 , :]

# %% [markdown]
# With iloc, we can also use the syntax `n:m` to select data from position `n` (included) to position `m` (excluded).

# %%
df.iloc[[1, 2], 0 : 3]

# %%
df.iloc[0:4:2, :]

# %% [markdown]
# ## 5. Selecting via conditions and callable

# %% [markdown]
# ### 5.2 Conditions

# %%
# One condition
df.loc[df.Humidity > 50, :]

# %%
## multiple conditions
df.loc[
    (df.Humidity > 50) & (df.Weather == 'Shower'), 
    ['Temperature','Wind'],
]

# %%
# Getting ValueError
df.iloc[df.Humidity > 50, :]

# %%
# Single condition
df.iloc[list(df.Humidity > 50)]

# %%
## multiple conditions
df.iloc[
    list((df.Humidity > 50) & (df.Weather == 'Shower')), 
    :,
]

# %% [markdown]
# ### 5.2 Callable

# %%
# Selecting columns
df.loc[:, lambda df: ['Humidity', 'Wind']]

# %%
# With condition
df.loc[lambda df: df.Humidity > 50, :]

# %%
df.iloc[lambda df: [0,1], :]

# %%
df.iloc[lambda df: list(df.Humidity > 50), :]

# %% [markdown]
# ## 6. `loc` and `iloc` are interchangeable when labels are 0-basedÂ integers

# %%
df = pd.read_csv(
    'data/data.csv', 
    header=None, 
    skiprows=[0],
)
df

# %% [markdown]
# Now, `loc`, a label-based data selector, can accept a single integer and a list of integer values.

# %%
df.loc[1, 2]

# %%
df.loc[1, [1, 2]]

# %% [markdown]
# `loc` and `iloc` are interchangeable when selecting via a single value or a list of values.

# %%
df.loc[1, 2] == df.iloc[1, 2]

# %%
df.loc[1, [1, 2]] == df.iloc[1, [1, 2]]

# %%


