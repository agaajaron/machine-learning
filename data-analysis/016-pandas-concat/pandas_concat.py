# %% [markdown]
# # Pandas concat tricks
# 
# This is a notebook for the medium article [Pandas concat() tricks you should know to speed up your dataÂ analysis](https://towardsdatascience.com/pandas-concat-tricks-you-should-know-to-speed-up-your-data-analysis-cd3d4fdfe6dd)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd

# %%
df1 = pd.DataFrame({
    'name': ['A', 'B', 'C', 'D'],
    'math': [60,89,82,70],
    'physics': [66,95,83,66],
    'chemistry': [61,91,77,70]
})
df1

# %%
df2 = pd.DataFrame({
    'name': ['E', 'F', 'G', 'H'],
    'math': [66,95,83,66],
    'physics': [60,89,82,70],
    'chemistry': [90,81,78,90]
})
df2

# %% [markdown]
# ## 1. Dealing with index and axis

# %%
pd.concat([df1,df2])

# %%
pd.concat([df1, df2],ignore_index=True)

# %%
pd.concat([df1, df2], axis=1)

# %% [markdown]
# ## 2. Avoiding duplicate indices

# %%
try:
    pd.concat([df1,df2], verify_integrity=True)
except ValueError as e:
    print('ValueError:', e)

# %% [markdown]
# ## 3. Adding a hierarchical index with keys and names options

# %%
res = pd.concat([df1,df2],keys=['Year 1','Year 2'])
res

# %%
res.loc['Year 1']

# %%
pd.concat(
    [df1, df2], 
    keys=['Year 1', 'Year 2'],
    names=['Class', None],
)

# %%
pd.concat(
    [df1, df2], 
    keys=['Year 1', 'Year 2'],
    names=['Class', None],
).reset_index(level=0)

# %%
# Pass a string to level
pd.concat(
    [df1, df2], 
    keys=['Year 1', 'Year 2'],
    names=['Class', None],
).reset_index(level='Class')

# %% [markdown]
# ## 4. Columns matching and sorting

# %%
df1 = pd.DataFrame({
    'name': ['A', 'B', 'C', 'D'],
    'chemistry': [61,91,77,70],
    'physics': [66,95,83,66],
    'math': [60,89,82,70],
})
df1

# %%
df2 = pd.DataFrame({
    'name': ['E', 'F', 'G', 'H'],
    'math': [66,95,83,66],
    'physics': [60,89,82,70],
    'chemistry': [90,81,78,90]
})
df2

# %%
pd.concat([df1, df2])

# %%
# sort by columns name
pd.concat([df1, df2], sort=True)

# %%
# custom sort
custom_sort = ['math', 'chemistry', 'physics', 'name']
res = pd.concat([df1, df2])
res[custom_sort]

# %% [markdown]
# ## 5. Loading and concatenating datasets from a bunch of CSV files

# %%
# Bad
import pathlib2 as pl2
ps = pl2.Path('data/sp3')

res = None
for p in ps.glob('*.csv'):
    if res is None:
        res = pd.read_csv(p)
    else:
        res = pd.concat([res, pd.read_csv(p)])
res

# %%
import pathlib2 as pl2
ps = pl2.Path('data/sp3')

dfs = (
    pd.read_csv(p, encoding='utf8') for p in ps.glob('*.csv')
)

res = pd.concat(dfs)
res

# %%


