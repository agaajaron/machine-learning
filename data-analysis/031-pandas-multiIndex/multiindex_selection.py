# %% [markdown]
# # Accessing data in a MultiIndex DataFrame
# 
# This is a notebook for the medium article [Accessing data in a MultiIndex DataFrame in Pandas
# ](https://bindichen.medium.com/accessing-data-in-a-multiindex-dataframe-in-pandas-569e8767201d)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
from pandas import IndexSlice as idx 

# %%
df = pd.read_csv('dataset.csv',
    index_col=[0,1],
    header=[0,1]
)

# %%
df = df.sort_index()
df

# %% [markdown]
# #### View Index Levels

# %%
df.columns.levels

# %%
df.index.levels

# %%
df.columns.get_level_values(0)

# %%
df.columns.get_level_values(1)

# %% [markdown]
# ## 1. Accessing first level

# %%
df.loc['London' , 'Day']

# %%
# To get all rows
df.loc[:, 'Day']

# %%
# To get all columns
df.loc['London' , :]

# %%
# This also works
df.loc['London' , '2019-07-02']

# %%
# Equivalent to df.loc['London', 'Day']
df.loc[('London', ) , ('Day', )]

# %%
# Equivalent to df.loc[:, 'Day']
df.loc[:, ('Day',)]

# %%
# Equivalent to df.loc['London' , :]
df.loc[('London', ) , :]

# %%
# Equivalent to df.loc['London' , '2019-07-02']
df.loc[('London' , '2019-07-02')]

# %% [markdown]
# ## 2. Multi-level index

# %%
df.loc['London', 'Day'].loc['2019-07-01']

# %%
# Use tuple
df.loc[('London', '2019-07-01'), 'Day']

# %%
# Select multiple rows
df.loc[ 
    ('London' , ['2019-07-01','2019-07-02'] ) ,
    'Day'
]

# %%
# Select multiple columns
df.loc[ 
    'London' ,
    ('Day', ['Weather', 'Wind'])
]

# %% [markdown]
# ## 3. Selecting a range of data viaÂ slice

# %%
# First level index
df.loc[
    'Cambridge':'Oxford',
    'Day'
]

# Above is a shorthand to
# df.loc[
#     ('Cambridge', ):('Oxford', ),
#     'Day'
# ]

# %%
# We are getting a SyntaxError
df.loc[
    ('London', '2019-07-01':'2019-07-03'),
    'Day'
]

# %%
# Correct way to slice
df.loc[
    ('London', '2019-07-01'):('London','2019-07-03'),
    'Day'
]

# %%
df.loc[
    ('Cambridge', '2019-07-01'):('London','2019-07-02'),
    'Day'
]

# %% [markdown]
# ## 4. Selecting all content using `slice(None)`

# %%
# Getting SyntaxError
df.loc[ 
    ( : , '2019-07-04'),
    'Day'
]

# %%
# Getting SyntaxError
df.loc[ 
    ('London', :),
    'Day'
]

# %%
# The correct way to select all content
df.loc[ 
    ('London', slice(None)),
    'Day'
]

# %%
# The correct way to select all content
df.loc[
    (slice(None) , '2019-07-04'), 
    'Day'
]

# %% [markdown]
# ## 5. Using cross-section `xs()`

# %%
# The xs() method of DataFrame additionally takes a level argument 
# to make selecting data at a particular level of a MultiIndex easier.
df.xs('2019-07-04', level='Date')

# %%
# multiple keys
df.xs(('London', '2019-07-04'), level=['City','Date'])

# %%
# You can also select on the columns with xs, by providing the axis argument.
df.xs('Wind', level=1, axis=1)

# %%
df.xs('Wind', level=1, axis=1, drop_level=False)

# %% [markdown]
# ## 6. Use `IndexSlice`

# %%
from pandas import IndexSlice as idx 

# %%
df.loc[ 
    idx[: , '2019-07-04'], 
    'Day'
]

# Equivlant to
# df.loc[ 
#     (slice(None) , '2019-07-04'), 
#     'Day'
# ]


# %%
rows = idx[: , '2019-07-01']
cols = idx['Day' , ['Max Temperature','Weather']]

df.loc[rows, cols]

# %%
# Use xs() with IndexSlice for selecting a range of data
rows= (
    idx['2019-07-02':'2019-07-04'], 
    'London'
)

df.xs(
    rows , 
    level = ['Date','City']
)

# %%


