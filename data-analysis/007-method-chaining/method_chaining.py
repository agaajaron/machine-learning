# %% [markdown]
# # Using Pandas method chaining to improve code readability
# 
# This is a notebook for the medium article [Using Pandas method chaining to improve code readability](https://medium.com/@bindiatwork/using-pandas-method-chaining-to-improve-code-readability-d8517c5626ac)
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

df = pd.read_csv('data/train.csv')
df.head()

# %%
plt.subplots(figsize=(8,5))
sns.heatmap(df.isnull(), 
            yticklabels=False, 
            cbar=False, 
            cmap='viridis')

# %% [markdown]
# ## Task 
# 
# Suppose we have been asked to take a look at passengers departed from Southampton, and calculate the survival rate for different age groups and Pclass.
# 1. Data cleaning: replace the missing Age with some form of imputation
# 2. Select passengers departed from Southampton
# 3. Convert ages to groups of age ranges: â‰¤12, Teen (â‰¤ 18), Adult (â‰¤ 60) and Older (>60)
# 4. Create a pivot table to display the survival rate for different age groups and Pclass
# 5. Improve the display of pivot table by renaming axis labels and formatting value.

# %% [markdown]
# ### 1. Data cleaning: replace the missing Age with some form of imputation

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
def replace_age_na(x_df, fill_map):
    cond=x_df['Age'].isna()
    res=x_df.loc[cond,'Pclass'].map(fill_map)
    x_df.loc[cond,'Age']=res
    return x_df

# %%
res = (
  pd.read_csv('data/train.csv')
    .pipe(replace_age_na, pclass_age_map)
)

res.head()

# %%
sns.heatmap(res.isnull(), 
            yticklabels=False, 
            cbar=False, 
            cmap='viridis')

# %% [markdown]
# ### 2. Select passengers departed from Southampton

# %%
res = (
  pd.read_csv('data/train.csv')
    .pipe(replace_age_na, pclass_age_map)
    .query('Embarked == "S"')
)

res.head()

# %%
res.Embarked.value_counts()

# %% [markdown]
# ### 3. Convert ages to groups of age ranges: â‰¤12, Teen (â‰¤ 18), Adult (â‰¤ 60) and OlderÂ (>60)

# %%
bins=[0, 13, 19, 61, sys.maxsize]
labels=['<12', 'Teen', 'Adult', 'Older']

res = (
  pd.read_csv('data/train.csv')
    .pipe(replace_age_na, pclass_age_map)
    .query('Embarked == "S"')
    .assign(ageGroup = lambda df: pd.cut(df['Age'], bins=bins, labels=labels))
)

res.head()

# %% [markdown]
# ### 4. Create a pivot table to display the survival rate for different age groups andÂ Pclass

# %%
bins=[0, 13, 19, 61, sys.maxsize]
labels=['<12', 'Teen', 'Adult', 'Older']

(
  pd.read_csv('data/train.csv')
    .pipe(replace_age_na, pclass_age_map)
    .query('Embarked == "S"')
    .assign(ageGroup = lambda df: pd.cut(df['Age'], bins=bins, labels=labels))
    .pivot_table(
        values='Survived', 
        columns='Pclass', 
        index='ageGroup', 
        aggfunc='mean')
)

# %% [markdown]
# ### 5. Improve the display of pivot table by renaming axis labels and formatting values.

# %%
bins=[0, 13, 19, 61, sys.maxsize]
labels=['<12', 'Teen', 'Adult', 'Older']

(
  pd.read_csv('data/train.csv')
    .pipe(replace_age_na, pclass_age_map)
    .query('Embarked == "S"')
    .assign(ageGroup = lambda df: pd.cut(df['Age'], bins=bins, labels=labels))
    .pivot_table(
        values='Survived', 
        columns='Pclass', 
        index='ageGroup', 
        aggfunc='mean')
    .rename_axis('', axis='columns')
    .rename('Class {}'.format, axis='columns')
    .style.format('{:.2%}')
)

# %%


# %% [markdown]
# This is a notebook for the medium article [Using Pandas method chaining to improve code readability](https://medium.com/@bindiatwork/using-pandas-method-chaining-to-improve-code-readability-d8517c5626ac)
# 
# Please check out article for instructions

# %%


