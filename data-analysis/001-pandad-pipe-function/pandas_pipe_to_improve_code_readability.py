# %% [markdown]
# # Using Pandas pipe function to improve code readability
# 
# This is a notebook for the medium article [Using Pandas pipe function to improve code readability](https://medium.com/@bindiatwork/using-pandas-pipe-function-to-improve-code-readability-96d66abfaf8)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import sys
import seaborn as sns
import matplotlib.pyplot as plt
# %matplotlib inline
# %config InlineBackend.figure_format = 'svg'

def load_data():
    return pd.read_csv('data/train.csv')

df = load_data()
df.head()

# %%
plt.subplots(figsize=(8,5))
sns.heatmap(df.isnull(), 
            yticklabels=False, 
            cbar=False, 
            cmap='viridis')

# %% [markdown]
# ## 1. Split Name into first name and secondÂ name

# %%
def split_name(x_df):
    def split_name_series(string):
        firstName, secondName=string.split(', ')
        return pd.Series(
            (firstName, secondName),
            index='firstName secondName'.split()
        )
    # Select the Name column and apply a function
    res=x_df['Name'].apply(split_name_series)
    x_df[res.columns]=res
    return x_df

# %%
res=(
    load_data()
    .pipe(split_name)
)

res.head()

# %% [markdown]
# ## 2. For Sex, substitute value male with M and female withÂ F

# %%
def substitute_sex(x_df):
    mapping={'male':'M','female':'F'}
    x_df['Sex']=df['Sex'].map(mapping)
    return x_df

# %%
res=(
    load_data()
    .pipe(split_name)
    .pipe(substitute_sex)
)

res.head()

# %% [markdown]
# ## 3. Replace the missing Age with some form of imputation

# %%
sns.boxplot(x='Pclass',
            y='Age',
            data=df,
            palette='winter')

# %%
pclass_age_map = {
  1: 37,
  2: 29,
  3: 24,
}

def replace_age_na(x_df,fill_map):
    cond=x_df['Age'].isna()
    res=x_df.loc[cond,'Pclass'].map(fill_map)
    x_df.loc[cond,'Age']=res

    return x_df

# %%
res=(
    load_data()
    .pipe(split_name)
    .pipe(substitute_sex)
    .pipe(replace_age_na, pclass_age_map)
)
res.head()

# %%
plt.subplots(figsize=(8,5))
sns.heatmap(res.isnull(), 
            yticklabels=False, 
            cbar=False, 
            cmap='viridis')

# %% [markdown]
# ## 4. Convert ages to groups of age ranges: â‰¤12, Teen (â‰¤18), Adult (â‰¤60), and OlderÂ (>60).

# %%
def create_age_group(x_df):
    bins=[0, 13, 19, 61, sys.maxsize]
    labels=['<12', 'Teen', 'Adult', 'Older']
    ageGroup=pd.cut(x_df['Age'],bins=bins,labels=labels)
    x_df['ageGroup']=ageGroup
    return x_df

# %%
res=(
    load_data()
    .pipe(split_name)
    .pipe(substitute_sex)
    .pipe(replace_age_na, pclass_age_map)
    .pipe(create_age_group)
)

res.head()

# %%


# %%


