# %% [markdown]
# # Converting data to a numeric type in Pandas
# 
# This is a notebook for the medium article [Converting data to a numeric type in Pandas](https://bindichen.medium.com/converting-data-to-a-numeric-type-in-pandas-db9415caab0b)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %%
def load_df(): 
  return pd.DataFrame({
    'string_col': ['1','2','3','4'],
    'int_col': [1,2,3,4],
    'float_col': [1.1,1.2,1.3,4.7],
    'mix_col': ['a', 2, 3, 4],
    'missing_col': [1.0, 2, 3, np.nan],
    'money_col': ['Â£1,000.00', 'Â£2,400.00', 'Â£2,400.00', 'Â£2,400.00'],
    'boolean_col': [True, False, True, True],
    'custom': ['Y', 'Y', 'N', 'N']
  })

# %%
df = load_df()
df

# %% [markdown]
# ### Display data types

# %%
df.dtypes

# %%
## Showing data type of a column
df.int_col.dtypes

# %%
df.info()

# %% [markdown]
# ## 1. Converting string/int to int/float

# %%
# string to int
df['string_col'] = df['string_col'].astype('int')
df.dtypes

# %%
# For more memory efficiency
df['string_col'] = df['string_col'].astype('int8')
df['string_col'] = df['string_col'].astype('int16')
df['string_col'] = df['string_col'].astype('int32')

# %%
# string to float
df['string_col'] = df['string_col'].astype('float')
df.dtypes

# %%
# For more precision
df['string_col'] = df['string_col'].astype('float128')
df.dtypes

# %%
# For more memory efficiency
df['string_col'] = df['string_col'].astype('float16')
df['string_col'] = df['string_col'].astype('float32')

# %% [markdown]
# ## 2. Converting float to int

# %%
df['float_col'] = df['float_col'].astype('int')
df

# %%
df = load_df()
df['float_col'] = df['float_col'].round(0).astype('int')
df

# %% [markdown]
# ## 3. Converting a column of mixed data types

# %%
# Getting ValueError
df['mix_col'] = df['mix_col'].astype('int')

# %%
df['mix_col'] = pd.to_numeric(df['mix_col'], errors='coerce')
df

# %%
# The output is float value
df['mix_col'].dtypes

# %%
# To convert it to integer
df['mix_col'] = pd.to_numeric(
    df['mix_col'], 
    errors='coerce'
).astype('Int64')

df['mix_col'].dtypes

# %%
df

# %%
df['mix_col'] = pd.to_numeric(
    df['mix_col'], 
    errors='coerce'
).fillna(0).astype('int')
df

# %% [markdown]
# ## 4. Handling missing values

# %%
df.missing_col.dtypes

# %%
## Getting ValueError
df['missing_col'].astype('int')

# %%
# Convert to Pandas Int64
df['missing_col'] = df['missing_col'].astype('Int64')
df

# %%
# Replacing NaN with 0
df['mix_col'] = df['missing_col'].fillna(0).astype('int')
df

# %% [markdown]
# ## 5. Converting money column to float

# %%
df['money_replace'] = df['money_col'].str.replace('Â£', '').str.replace(',','')
df['money_replace'] = pd.to_numeric(df['money_replace'])
df['money_replace']

# %%
df['money_regex'] = df['money_col'].str.replace('[\Â£\,]', '', regex=True)
df['money_regex'] = pd.to_numeric(df['money_replace'])
df['money_regex']

# %% [markdown]
# ## 6. Converting boolean to 0/1

# %%
df

# %%
df['boolean_col'] = df['boolean_col'].astype('int') 
df

# %% [markdown]
# ## 7. Convert multiple data columns at once

# %%
# Reset DataFrame
df = load_df()

# Run converting one at a time
df['string_col'] = df['string_col'].astype('float16')
df['int_col'] = df['int_col'].astype('float16')
df

# %%
# Reset DataFrame
df = load_df()

# Converting multiple columns at once
df = df.astype({
    'string_col': 'float16',
    'int_col': 'float16'
})
df

# %% [markdown]
# ## 8. Defining data type of each column when reading a CSV file

# %%
df = pd.read_csv(
    'test.csv', 
    dtype={
        'string_col': 'float16',
        'int_col': 'float16'
    }
)
df.dtypes

# %% [markdown]
# ## 9. Creating a custom function to convert data to numeric

# %%
df = load_df()

# %%
def convert_money(value):
    value = value.replace('Â£','').replace(',', '')
    return float(value)

df['money_col'].apply(convert_money)

# %%
# lambda function
df['money_col'].apply(lambda v: v.replace('Â£','').replace(',', '')).astype('float')

# %% [markdown]
# ## 10. `astype()` vs `to_numeric()`

# %% [markdown]
# The simplest way to convert data type from one to the other is to use `astype()` method. The method is supported by both Pandas **DataFrame** and **Series**. If you already have a numeric data type (int8, int16, int32, int64, float16, float32, float64, float128, and boolean) you can also use `astype()` to:
# 
# * convert it to another numeric data type (int to float, float to int, etc.)
# * use it to downcast to a smaller or upcast to a larger byte size
# 
# However, `astype()` wonâ€™t work for a column of mixed types. For instance, the `mixed_col` has `a` and `missing_col` has `NaN`. If we try to use `astype()` we would get a **ValueError**. As of Pandas 0.20.0, this error can be suppressed by setting the argument `errors='ignore'`, but your original data will be returned untouched.
# 
# The Pandas `to_numeric()` function can handle these values more gracefully. Rather than fail, we can set the argument `errors='coerce'` to coerce invalid values to `NaN`

# %%


