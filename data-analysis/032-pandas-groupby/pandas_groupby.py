# %% [markdown]
# # Pandas groupby()
# 
# This is a notebook for the medium article [Pandas groupby](https://bindichen.medium.com/all-pandas-groupby-you-should-know-for-grouping-data-and-performing-operations-2a8ec1327b5)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %%
df = pd.read_csv('data/titanic/train.csv')

# %%
df.head()

# %% [markdown]
# ## 1. What is Pandas groupby()

# %%
# It returns a DataFrameGroupBy object
df_groupby_sex = df.groupby('Sex')
type(df_groupby_sex)

# %%
# To get the number of groups
df_groupby_sex.ngroups

# len(df_groupby_sex)

# %%
# Stat of each group
df_groupby_sex.size()

# %%
# Get groupby objects
df_groupby_sex.groups

# %%
df_groupby_sex.first()

# %%
df_groupby_sex.last()

# %%
# To retrieve one of the created groups
df_female = df_groupby_sex.get_group('female')
df_female.head()

# %%
# Display all methods
import IPython

methods = [method_name for method_name in dir(df_groupby_sex) 
           if callable(getattr(df_groupby_sex, method_name)) & ~method_name.startswith('_')]

print(IPython.utils.text.columnize(methods))

# %% [markdown]
# ## 2. The â€œgroup byâ€ process: split-apply-combine
# 
# Generally speaking, â€œgroup byâ€ is referring to a process involving one or more of the following steps:
# * Splitting the data into groups
# * Applying a function to each group independently
# * Combining the results into a data structure.

# %% [markdown]
# ## 3. Aggregation

# %% [markdown]
# ### With column

# %%
df.groupby('Sex').Age.max()

# %%
df.groupby('Sex').Age.min()

# %%
df.groupby('Sex').Age.median()

# %%
df.groupby('Sex').Age.count()

# %% [markdown]
# ### With `agg()`
# * With multiple aggregation functions
# * Custom column name
# * Custom aggregator

# %%
# there is a function called .agg() and it allows us to specify multiple aggregation functions at once
df.groupby('Sex').Age.agg(['max', 'min', 'count', 'median', 'mean'])

# %%
# with custom column name
df.groupby('Sex').Age.agg(
    sex_max=('max'),
    sex_min=('min'),
)

# %%
# Custom aggregation function
def categorize(x):
    m = x.mean()
    return True if m > 29 else False

df.groupby('Sex').Age.agg(['max', 'mean', categorize])

# %%
# Use lambda
df.groupby('Sex').Age.agg(
    ['max', 'mean', lambda x: True if x.mean() > 29 else False]
)

# %% [markdown]
# ### Without column

# %%
# Turns out when writting a groupby you don't actually have to specify a column like beer_servings. Without a column, 
# it will perform the aggregation across all of the numeric columns 
df.groupby('Sex').mean()

# %%
df.groupby('Sex').agg(['mean', 'median'])

# %% [markdown]
# ## 4. Transforming data

# %%
# A lambda expression for Standardization.
standardization = lambda x: (x - x.mean()) / x.std()

# %%
df.groupby('Sex').Age.transform(standardization)

# %%
df.groupby('Sex').Age.apply(standardization)

# %% [markdown]
# ## 5. Filtering data

# %%
# Let's group by Cabin and take a quick look at the size for each group
df.groupby('Cabin').size()

# %%
# filter data to return all passengers that lived in a cabin has â‰¥ 4 people.
df.groupby('Cabin').filter(lambda x: len(x) >= 4)

# %% [markdown]
# ## 6. Group by multiple category

# %%
# Creating a subset
subset = df.loc[:, ['Sex', 'Pclass', 'Age', 'Fare']]

# %%
# Grouping by multiple categories
subset.groupby(['Sex', 'Pclass']).mean()

# %% [markdown]
# ## 7. Resetting index with `as_index` 

# %%
# Group by multi column
df_groupby_multi = subset.groupby(['Sex', 'Pclass']).mean()

# %%
df_groupby_multi.reset_index()

# %%
# A better way is to set as_index=False
subset.groupby(['Sex', 'Pclass'], as_index=False).mean()

# %% [markdown]
# ## 8. Handling missing values in the group keys

# %%
subset.head()

# %%
# Create some missing values in Sex column
subset.iloc[80:100, 0] = np.nan

# %%
subset.isna().sum()

# %%
# The groupby function ignores the missing values by default.
subset.groupby(['Sex', 'Pclass']).mean()

# %%
subset.groupby(['Sex', 'Pclass'], dropna=False).mean()

# %% [markdown]
# ## Display it in visual form

# %%
# %matplotlib inline

# %%
subset.groupby('Sex').mean().plot(kind='bar')

# %%


