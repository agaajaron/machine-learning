# %% [markdown]
# # 6 Pandas Tricks
# 
# This is a notebook for the medium article [6 Pandas Tricks you should know to speed up your data analysis](https://medium.com/@bindiatwork/6-pandas-tricks-you-should-know-to-speed-up-your-data-analysis-d3dec7c29e5)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %% [markdown]
# ## Data preparation

# %%
import pandas as pd

def load_data():
    return pd.read_csv('data/train.csv')

df = load_data()

# %%
df.head()

# %%
df.info()

# %% [markdown]
# ### 1. Select columns by data type

# %%
df.dtypes

# %%
# This include both int and float columns
df.select_dtypes(include='number').head()

# %%
# select just object columns
df.select_dtypes(include='object')

# %%
# select multiple data types
df.select_dtypes(include=['int', 'datetime', 'object'])

# %%
# exclude certain data types
df.select_dtypes(exclude='int')

# %% [markdown]
# ### 2. Convert strings to numbers

# %%
df = pd.DataFrame({ 'product': ['A','B','C','D'], 
                   'price': ['10','20','30','40'],
                   'sales': ['20','-','60','-']
                  })

# %%
df

# %%
df.dtypes

# %%
# Use Python type
df['price'] = df['price'].astype(int)

# %%
# alternatively, pass { col: dtype }
df = df.astype({'price': 'int'})

# %%
df.dtypes

# %%
# use to_numeric to convert the strings with Invalid characters
df['sales'] = pd.to_numeric(df['sales'], errors='coerce')

# %%
df

# %%
df.dtypes

# %% [markdown]
# ### 3. detect and handle missing values

# %%
df = load_data()
df.info()

# %%
df.isnull().sum()

# %%
df.isnull().sum().sum()

# %%
df.isna().mean()

# %% [markdown]
# #### Dropping missing values

# %%
# To drop rows if any NaN values are present
df.dropna(axis = 0)

# %%
# To drop columns if any NaN values are present
df.dropna(axis = 1)

# %%
# To drop columns in which more than 10% of values are missing
df.dropna(thresh=len(df)*0.9, axis=1)

# %% [markdown]
# #### Replacing missing values

# %%
# To replace all NaN values with a scalar
df.fillna(value=10)

# %%
# To replace NaN values with the values in the previous row.
df.fillna(axis=0, method='ffill')

# %%
# To replace NaN values with the values in the previous column.
df.fillna(axis=1, method='ffill')

# %%
# Replace with the values in the next row
df.fillna(axis=0, method='bfill')

# %%
# Replace with the values in the next column
df.fillna(axis=1, method='bfill')

# %%
# To replace NaN values with the mean
df['Age'].fillna(value=df['Age'].mean(), inplace=True)

df

# %% [markdown]
# ### 4. Convert continuous data into categorical data

# %%
df = load_data()

# %%
df['Age'].head(8)

# %%
df['Age'].hist()

# %%
import sys

df['ageGroup']=pd.cut(
    df['Age'], 
    bins=[0, 13, 19, 61, sys.maxsize], 
    labels=['<12', 'Teen', 'Adult', 'Older']
)

# %%
df.head()

# %%
df['ageGroup'].head(8)

# %% [markdown]
# ### 5. Create a DataFrame from the clipboard

# %% [markdown]
# Suppose we have the following data and we want to create a data frame from it:
# 
# ```
#       product   price
# 0    A         10
# 1    B         20
# 2    C         30
# 4    D         40
# ```

# %% [markdown]
# Select the data above and copy it to the clipboard

# %%
df = pd.read_clipboard()
df

# %% [markdown]
# ### 6. Build a DataFrame from multiple files

# %%
from glob import glob

files = sorted(glob('data/data_row_*.csv'))
files

# %% [markdown]
# #### For row-wise

# %%
pd.read_csv('data/data_row_1.csv')

# %%
pd.read_csv('data/data_row_2.csv')

# %%
files = sorted(glob('data/data_row_*.csv'))
pd.concat((pd.read_csv(file) for file in files), ignore_index=True)

# %% [markdown]
# #### For column-wise

# %%
pd.read_csv('data/data_col_1.csv')

# %%
pd.read_csv('data/data_col_2.csv')

# %%
files = sorted(glob('data/data_col_*.csv'))
pd.concat((pd.read_csv(file) for file in files), axis=1)

# %% [markdown]
# ## That's it
# 
# Thanks for reading
# 
# This is a notebook for the medium article [6 Pandas Tricks you should know to speed up your data analysis](https://medium.com/@bindiatwork/6-pandas-tricks-you-should-know-to-speed-up-your-data-analysis-d3dec7c29e5)
# 
# Please check out article for instructions

# %%


