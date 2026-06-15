# %% [markdown]
# # Pandas pivot table
# 
# This is a notebook for the medium article [A Practical Introduction to Pandas pivot_table() function](https://medium.com/@bindiatwork/a-practical-introduction-to-pandas-pivot-table-function-3e1002dcd4eb)
# 
# Please check out article for instructions
# 
# ## Copyright
# 
# This notebook and the medium article are Copyright (c) B. Chen. You are
# 
# * free for study
# * free for making copies of the notebooks or forking this repo for your own private use
# * **not allowed for commercial or broadcast use**

# %%
import pandas as pd

# %% [markdown]
# ## The Data

# %%
def load_data():
    return pd.read_csv('data/coffee_sales.csv', parse_dates=['order_date'])

# %%
df = load_data()
df.head()

# %%
df.info()

# %% [markdown]
# ## 1. Simplest Pivot table

# %%
df.pivot_table(index='region')

# %%
# With multiple indexes
df.pivot_table(index=['region', 'product_category'])

# %%
# Multiple indexes with different order
df.pivot_table(index=['product_category', 'region'])

# %% [markdown]
# ## 2. Specifying `values` and performing aggregation

# %%
# Specifying values
df.pivot_table(index=['region'], values=['sales'])

# %%
df.pivot_table(index=['region'], values=['sales'], aggfunc='sum')

# %%
# the dict equivalent
df.pivot_table(index=['region'], values=['sales'], aggfunc={ 'sales': 'sum' })

# %%
df.pivot_table(index=['region'], values=['sales'], aggfunc=['sum', 'count'])

# %% [markdown]
# ## 3. Seeing break down using `columns`

# %%
# See break down by product category
df.pivot_table(index=['region'], values=['sales'], aggfunc='sum', columns=['product_category'])

# %% [markdown]
# ## 4. Replacing missing values

# %%
# Remove NaN from above output
df.pivot_table(index=['region'], values=['sales'], aggfunc='sum', columns=['product_category'], fill_value=0)

# %% [markdown]
# ## 5. Displaying multiple `values` and adjusting view

# %%
df.pivot_table(index=['region'], values=['sales', 'cost'], aggfunc='sum', columns=['product_category'], fill_value=0)

# %%
# Move product_category to the index to get a better view
df.pivot_table(index=['region', 'product_category'], values=['sales', 'cost'], aggfunc='sum', fill_value=0)

# %% [markdown]
# ## 6. Showing total

# %%
df.pivot_table(index=['region', 'product_category'], values=['sales', 'cost'], aggfunc='sum', fill_value=0, margins=True)

# %% [markdown]
# ## 7. Generating a monthly report

# %%
# Let's generate a monthly sales report
month_gp = pd.Grouper(key='order_date',freq='M')
cond = df["order_date"].dt.year == 2010

(
    df[cond]
    .pivot_table(index=['region','product_category'],
        columns=[month_gp],
        values=['sales'],
        aggfunc=['sum'])
)

# %% [markdown]
# ## That's it
# 
# This is a notebook for the medium article [A Practical Introduction to Pandas pivot_table() function](https://medium.com/@bindiatwork/a-practical-introduction-to-pandas-pivot-table-function-3e1002dcd4eb)
# 
# Please check out article for instructions

# %%


