# %% [markdown]
# # 8 Pandas display options
# 
# This is a notebook for the medium article [8 Commonly used Pandas display options you should know](https://bindichen.medium.com/8-commonly-used-pandas-display-options-you-should-know-a832365efa95)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %%
df = pd.read_csv('titanic/titanic_train.csv')

# %%
df.head()

# %% [markdown]
# ## 1. Showing more rows

# %%
df

# %%
# By default, Pandas doesn't want to over run your display
# It displays the first 5 rows and last 5 rows elipiss 
pd.get_option('display.max_rows')

# %%
# Use attribute
pd.options.display.max_rows

# %%
# Set to a value, for example 200 rows
pd.set_option('display.max_rows', 200)

# pd.options.display.max_rows = 200

# %%
# To show all rows 
pd.set_option('display.max_rows', None)

# Use attribute
# pd.options.display.max_rows = None

# %%
# To reset
pd.reset_option('display.max_rows')

# %% [markdown]
# ## 2. Showing more columns

# %%
pd.get_option('display.max_columns')

# %%
pd.options.display.max_columns

# %%
# 
pd.DataFrame(np.random.randn(5, 21))

# %%
pd.set_option('display.max_columns', 30)

# pd.options.display.max_columns = 30

# %%
pd.DataFrame(np.random.randn(5, 21))

# %%
# Show all coloumns
pd.set_option('display.max_columns', None)

# pd.options.display.max_columns = None

# %%
# To reset
pd.reset_option('display.max_columns')

# %% [markdown]
# ## 3. Changing Column max width

# %%
df.head()

# %%
pd.get_option('display.max_colwidth')

# %%
pd.options.display.max_colwidth

# %%
pd.get_option('display.max_colwidth')

# %%
pd.set_option('display.max_colwidth', 500)

# pd.options.display.max_colwidth = 500

# %%


# %%
df.head()

# %%
# Show all characters
pd.set_option('display.max_colwidth', None)

# pd.options.display.max_colwidth = None

# %%
df.head()

# %%
# To reset
pd.reset_option('display.max_colwidth')

# %% [markdown]
# ## 4. Setting precision for float columns

# %%
df.head()

# %%
pd.DataFrame(np.random.randn(2, 3))

# %%
pd.get_option('display.precision')

# %%
pd.options.display.precision

# %%
# This is not affecting the underlying data, it is only affecting the display
pd.set_option('display.precision', 2)

# pd.options.display.precision = 2

# %%
df.head()

# %%
pd.DataFrame(np.random.randn(2, 3))

# %%
pd.reset_option('display.precision')

# %% [markdown]
# ## 5. Formatting the display for numbers

# %% [markdown]
# ### Formatting big number with comma

# %%
df_test = pd.DataFrame([100000.12345, 2000000.5678, 34500000.6789, 456000.7890],
                  index=[1,2,3,4],
                  columns=['test'])
df_test

# %%
pd.set_option('display.float_format',  '{:,}'.format)
df_test

# %% [markdown]
# ### Setting decimal format

# %%
# note value are rounded
pd.set_option('display.float_format',  '{:,.2f}'.format)
df_test

# %% [markdown]
# ### Formatting with a dollar or percent sign

# %%
pd.reset_option('display.float_format')

df_test = pd.DataFrame([12.3456, 234.5678, 345.6789, 456.7890],
                  index=[1,2,3,4],
                  columns=['test'])
df_test

# %%
pd.set_option('display.float_format', '{:.2f}%'.format)
df_test

# %%
pd.set_option('display.float_format', '${:.2f}'.format)
df_test

# %%
pd.reset_option('display.float_format')

# %% [markdown]
# ## 6. Changing plotting backend

# %%
import pandas as pd
import numpy as np
pd.set_option('plotting.backend', 'matplotlib') 

data = pd.Series(np.random.randn(100).cumsum())
data.plot()

# %%
pd.reset_option('plotting.backend')

# %% [markdown]
# ## 7. Configuring the output of `info()`

# %%
pd.options.display.max_info_columns

# %%
pd.options.display.max_info_rows

# %%
df.info()

# %%
pd.set_option("max_info_rows", 5)

# %%
df.info()

# %%
pd.set_option("max_info_rows", 900)

# %%
df.info()

# %% [markdown]
# ## 8. Printing out current settings and resetÂ all options

# %%
pd.describe_option()

# %%
# specific searching, rows display options
pd.describe_option('rows')

# %%
# reset all options
pd.reset_option('all')

