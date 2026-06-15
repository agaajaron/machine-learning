# %% [markdown]
# # Pandas rename columns
# 
# This is a notebook for the medium article [Pandas rename columns](https://bindichen.medium.com/renaming-columns-in-a-pandas-dataframe-1d909360ddc6)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd

# %%
def load_data(): 
    df_all = pd.read_csv('data/titanic/train.csv')
    # Take a subset
    return df_all.loc[:, ['PassengerId', 'Pclass', 'Name', 'Sex']]

# %% [markdown]
# https://www.youtube.com/watch?v=0uBirYFhizE

# %%
df = load_data()

# %%
df.head()

# %% [markdown]
# ## 1. Passing a list of names to `columns` attribute

# %%
# Access column names
df.columns

# %%
# Rename columns
df.columns = ['Id', 'Class', 'Name', 'Sex']
df.head()

# %% [markdown]
# A disadvantage with this approach is that we need to provide names for all columns even if we want to rename only some of them.

# %%
# Getting ValueError: Length mismatch
df.columns = ['Id', 'Class']

# %% [markdown]
# ## 2. Using `rename()` function

# %% [markdown]
# ### 2.1 Rename columns using a dictionary mapping

# %%
df = load_data()

# %%
# Rename columns
#   PassengerId  ->  Id
#   Pclass       ->  Class
df.rename(
    columns=({ 'PassengerId': 'Id', 'Pclass': 'Class'}), 
    inplace=True,
)

# %%
df.head()

# %% [markdown]
# ### 2.2 Rename column using a function

# %%
df = load_data()

# %%
# Passing `str.lower` function to lowercase column names
df.rename(columns=str.lower).head()

# %%
# Custom function
def toUpperCase(string):
    return string.upper()

df.rename(columns=toUpperCase).head()

# %%
# Use lambda expression
df.rename(columns=lambda s: s.upper()).head()

# %% [markdown]
# ### 2.3 Rename index

# %%
df = pd.DataFrame(
    { "ID": [1, 2], "City": ['London', 'Oxford']}, 
    index=['A1', 'A2'],
)
df

# %%
# Use dict mapping
df.rename({ 'A1': 'B1', 'A2': 'B2'})

# %%
df.rename(str.lower, axis=0)

# %% [markdown]
# ## 3. Using read_csv() with `names` argument

# %%
# Preview
df = pd.read_csv('data/titanic/train.csv')
df.head()

# %%
new_names = ['ID', 'Survived', 'Class', 'Name', 'Sex']

df = pd.read_csv(
    'data/titanic/train.csv', 
    names=new_names,           # Rename columns
    header=0,                  # 
    usecols=[0,1,2,3,4],       # Read the first 5 columns
)
df.head()

# %% [markdown]
# ## 4. Using `columns.str.replace`

# %%
df = pd.DataFrame(
    { "account id": [1, 2], "uk city": ['London', 'Oxford']}, 
    index=['A1', 'A2'],
)
df

# %%
df.columns = df.columns.str.replace(' ', '_')

# %%
df.head()

# %% [markdown]
# ## 5. Renaming columns via `set_axis()`

# %%
df = load_data()
df.head()

# %%
df.set_axis(
    ['Id', 'Class', 'Name', 'Sex'], 
    axis=1,
).head()

# %%


