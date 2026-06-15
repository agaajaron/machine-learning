# %% [markdown]
# # Pandas find and remove duplicate rows
# 
# This is a notebook for the medium article [Pandas find and remove duplicate rows](https://bindichen.medium.com/finding-and-removing-duplicate-rows-in-pandas-dataframe-c6117668631f)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd

# %%
def load_data(): 
    df_all = pd.read_csv('train.csv')
    # Take a subset
    return df_all.loc[:300, ['Survived', 'Pclass', 'Sex', 'Cabin', 'Embarked']].dropna()

# Load a subset
df = load_data()

# %%
df.head()

# %% [markdown]
# ## 1. Finding duplicate rows

# %%
# For single column
df.Cabin.duplicated()

# %%
# For a DataFrame as a whole
df.duplicated()

# %%
# To consider certain columns for identifying duplicates
df.duplicated(subset=['Survived', 'Pclass', 'Sex'])

# %% [markdown]
# ## 2. Counting duplicates and non-duplicates

# %%
df.Cabin.duplicated().sum()

# %%
df.duplicated().sum()

# %%
df.duplicated(subset=['Survived', 'Pclass', 'Sex']).sum()

# %%
# Count the number of non-duplicates
(~df.duplicated()).sum()

# %% [markdown]
# ## 3. Extracting duplicate rows using `loc`

# %%
# This allows us to see the rows that were identified by duplicated()
df.loc[df.duplicated(), :]

# %% [markdown]
# ## 4. Determing which duplicates to mark using `keep`

# %%
# `keep` defaults to `'first'`
df.loc[df.duplicated(keep='first'), :]

# %%
df.loc[df.duplicated(keep='last'), :]

# %%
# There is a third option we can use keep=False. It marks all duplicates as True
df.loc[df.duplicated(keep=False), :]

# %% [markdown]
# ## 5. Dropping duplicates rows

# %%
# Note that we started out as 80, now it's 77
# It is not accured in place by default, we can change it to in place by `inplace=True`
df.drop_duplicates()

# %%
# Use keep='last' to keep the last occurrence 
df.drop_duplicates(keep='last')

# %%
# To drop all duplicates
df.drop_duplicates(keep=False)

# %%
# Similarly, we can consider a certain columns for dropping duplicates
df.drop_duplicates(subset=['Survived', 'Pclass', 'Sex'])

# %%


