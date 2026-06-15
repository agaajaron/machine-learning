# %% [markdown]
# # Pandas Custom Sort
# 
# This is a notebook for the medium article [How to do a Custom Sort on Pandas DataFrame](https://bindichen.medium.com/how-to-do-a-custom-sort-on-pandas-dataframe-ac18e7ea5320)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

from pandas.api.types import CategoricalDtype

# %%
df = pd.DataFrame({
    'cloth_id': [1001, 1002, 1003, 1004, 1005, 1006],
    'size': ['S', 'XL', 'M', 'XS', 'L', 'S'],
})

# %%
df

# %% [markdown]
# ## 1. Take a look at the problem

# %%
df.sort_values('size')

# %% [markdown]
# ## 2. Create a new column for custom sorting

# %%
df_mapping = pd.DataFrame({
    'size': ['XS', 'S', 'M', 'L', 'XL'],
})

sort_mapping = df_mapping.reset_index().set_index('size')

# %%
sort_mapping

# %%
# Create a new column size_num
df['size_num'] = df['size'].map(sort_mapping['index'])
df

# %%
df.sort_values('size_num')

# %% [markdown]
# ## 3. Cast data to category type with orderedness using `CategoricalDtype`

# %%
from pandas.api.types import CategoricalDtype

df = pd.DataFrame({
    'cloth_id': [1001, 1002, 1003, 1004, 1005, 1006],
    'size': ['S', 'XL', 'M', 'XS', 'L', 'S'],
})

# %%
cat_size_order = CategoricalDtype(
    ['XS', 'S', 'M', 'L', 'XL'], 
    ordered=True
)

# %%
df['size'] = df['size'].astype(cat_size_order)

# %%
df['size']

# %%
df.sort_values('size')

# %% [markdown]
# ### 3.1 View category codes property with the `Series.cat` accessor

# %%
from pandas.api.types import CategoricalDtype

df = pd.DataFrame({
    'cloth_id': [1001, 1002, 1003, 1004, 1005, 1006],
    'size': ['S', 'XL', 'M', 'XS', 'L', 'S'],
})

cat_size_order = CategoricalDtype(
    ['XS', 'S', 'M', 'L', 'XL'], 
    ordered=True
)
df['size'] = df['size'].astype(cat_size_order)
df.sort_values('size')

# %%
df['codes'] = df['size'].cat.codes

# %%
df

# %%
df.info()

# %% [markdown]
# ## 4. Sort by multiple variables

# %%
from pandas.api.types import CategoricalDtype

df = pd.DataFrame({
    'order_id': [1001, 1002, 1003, 1004, 1005, 1006, 1007],
    'customer_id': [10, 12, 12, 12, 10, 10, 10],
    'month': ['Feb', 'Jan', 'Jan', 'Feb', 'Feb', 'Jan', 'Feb'],
    'day_of_week': ['Mon', 'Wed', 'Sun', 'Tue', 'Sat', 'Mon', 'Thu'],
})

df

# %%
cat_day_of_week = CategoricalDtype(
    ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], 
    ordered=True
)
cat_month = CategoricalDtype(
    ['Jan', 'Feb', 'Mar', 'Apr'], 
    ordered=True,
)

# %%
df['day_of_week'] = df['day_of_week'].astype(cat_day_of_week)
df['month'] = df['month'].astype(cat_month)

# %%
df.sort_values(['month', 'day_of_week'])

# %%
df.sort_values(['customer_id', 'month', 'day_of_week'])

# %%


# %%


