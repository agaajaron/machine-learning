# %% [markdown]
# # Pandas Series
# 
# This is a notebook for the medium article [A Practical Introduction to Pandas Series](https://bindichen.medium.com/a-practical-introduction-to-pandas-series-9915521cdc69)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %% [markdown]
# ## 1. Creating a Series

# %% [markdown]
# ### 1.1 from a Python list

# %%
companies = ['Google', 'Microsoft', 'Facebook', 'Apple']

pd.Series(companies)

# %%
# Custom Index
pd.Series(companies,index=[100,101,102,103])

# %%
# Custom Index
pd.Series(companies,index=['GOOGL','MSFT','FB','AAPL'])

# %% [markdown]
# ### 1.2 from a dict

# %%
companies = {
    'a': 'Google',
    'b': 'Microsoft',
    'c': 'Facebook',
    'd': 'Apple'
}
pd.Series(companies)

# %%
# When index is specified
pd.Series(
    companies, 
    index=['a', 'b', 'd']
)

# %% [markdown]
# ### 1.3 from a scalar

# %%
pd.Series(10, index=[100, 101, 102, 103])

# %% [markdown]
# ### 1.4 with the read_csv()

# %% [markdown]
# By default, the Pandas `read_csv()` function will import data as a DataFrame.

# %%
pd.read_csv('data.csv')

# %% [markdown]
# If we want the data to be imported into a Series instead of a DataFrame, we can provide additional arguments `usecols` and `squeeze`. The `squeeze=True` will convert a DataFrame of one column into a Series.

# %%
pd.read_csv('data.csv', usecols=['product'], squeeze=True)

# %% [markdown]
# ## 2. Retrieving data

# %% [markdown]
# ### 2.1 with position

# %%
s = pd.Series([1,2,3,4,5],index = ['a','b','c','d','e'])

s[0]

# %%
s[:3]

# %%
s[-3:]

# %%
# Retrieving elements within a range
s[2:4]

# %%
# Retrieving elements by step
s[::2]

# %% [markdown]
# ### 2.2 with index/label

# %%
s = pd.Series([1,2,3,4,5],index = ['a','b','c','d','e'])

# %%
s['a']

# %%
s[['b','c','d']]

# %% [markdown]
# ## 3. Attributes

# %%
companies = ['Google', 'Microsoft', 'Facebook', 'Apple']
s = pd.Series(companies)

# %% [markdown]
# ### 3.1 Values andÂ indexes

# %%
# The values attribute returns an array of all the values within the series.
s.values

# %%
# The index attribute returns a RangeIndex object. 
# We can see it starts at 0 and stops at 5. 
# The last part is called step and that's telling us that it's incrementing by 1
s.index

# %%
# The is_unique attribute returns a boolean (True or False). 
# It is a really convenient way to check if every series value is unique or not.
s.is_unique

# %% [markdown]
# ### 3.2 Data type andÂ size

# %%
s.dtype

# %%
s.size

# %%
s.shape

# %%
s.ndim

# %% [markdown]
# ## 4. Methods

# %% [markdown]
# A method as mentioned actually does something to the object. It may be manipulating it, or adding value, or do some calculation with the object's values.

# %%
prices = [10, 5, 3, 2.5, 8, 11]

s = pd.Series(prices)

# %% [markdown]
# ### 4.1 Showing rows

# %%
s.head()

# %%
s.head(2)

# %%
s.tail(2)

# %% [markdown]
# ### 4.2 Performing aggregations

# %%
s.mean()

# %%
s.sum()

# %%
s.product()

# %%
s.agg(['mean','sum','product'])

# %% [markdown]
# ### 4.3 Counting values

# %%
s = pd.Series(['a','b','b','a','a'])

# %%
s.unique()

# %%
s.nunique()

# %%
s.value_counts()

# %% [markdown]
# ### 4.4 Sorting by values or indexÂ labels

# %%
prices = [10, 5, 3, 2.5, 8, 11]

s = pd.Series(prices)

# %%
# ascending by default
s.sort_values()

# %%
# To sort it in descenting order
s.sort_values(ascending=False)

# %%
# To modify the original series
s.sort_values(inplace=True)
s

# %%
# ascending by default
s.sort_index()

# %%
# To sort it in descenting order
s.sort_index(ascending=False)

# %%
# To modify the original series
s.sort_index(inplace=True)

# %% [markdown]
# ### 4.5 Working with missingÂ values

# %%
s = pd.Series([1, 2, 3, np.nan, np.nan])

# %%
s.isna()

# %%
s.isna().sum()

# %%
s.count()

# %% [markdown]
# ### 4.6 Searching values

# %%
prices = [10, 5, 3, 2.5, 8, 11]

s = pd.Series(prices)

# %%
s.nlargest()

# %%
s.nlargest(2)

# %%
s.le(5, fill_value=0)

# %%
s <= 5

# %% [markdown]
# ## 5. Working with Python built-in functions

# %%
prices = [10, 5, 3, 2.5, 8, 11]

s = pd.Series(prices)

# %%
len(s)

# %%
type(s)

# %%
dir(s)

# %%
list(s)

# %%
dict(s)

# %% [markdown]
# Python `in` keyword returns a boolean value that compares the value you provide to the values in the list. It's going to return `True` if it exists among those values and `False` if it does not.

# %%
# by default Pandas is going to look among the index labels not the actual values within the Series. 
2.5 in s

# %%
2.5 in s.values

