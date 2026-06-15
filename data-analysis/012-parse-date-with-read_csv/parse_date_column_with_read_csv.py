# %% [markdown]
# # Tricks to parse date columns with Pandas read_csv()
# 
# This is a notebook for the medium article [4 tricks you should know to parse date columns with Pandas read_csv()](https://towardsdatascience.com/4-tricks-you-should-know-to-parse-date-columns-with-pandas-read-csv-27355bb2ad0e)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd

# %% [markdown]
# ### 1. Reading date columns from a CSV file

# %%
# Date columns will be represented as an object by default
df = pd.read_csv('data/data_1.csv')
df.info()

# %%
df = pd.read_csv('data/data_1.csv', parse_dates=['date'])
df.info()

# %%
df

# %% [markdown]
# ### 2. Day first input

# %%
pd.read_csv('data/data_1.csv', 
            parse_dates=['date'], 
            dayfirst=True)

# %% [markdown]
# ### 3. Combining multiple columns to aÂ datetime

# %%
df = pd.read_csv('data/data_2.csv',
                 parse_dates=[['year', 'month', 'day']])
df.info()

# %%
# custom column name
df = pd.read_csv('data/data_2.csv',
                 parse_dates={ 'date': ['year', 'month', 'day'] })
df.info()

# %% [markdown]
# ### 4. Customizing date parser

# %%
# write your own parser to support a different date format, 
# for example, YYYY DD MM HH:MM:SS

from datetime import datetime

custom_date_parser = lambda x: datetime.strptime(x, "%Y-%d-%m %H:%M:%S")

df = pd.read_csv('data/data_3.csv',
                 parse_dates=['date'],
                date_parser=custom_date_parser)
df.info()

# %%
df

# %%


