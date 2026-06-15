# %% [markdown]
# # Working with datetime in Pandas DataFrame
# 
# This is a notebook for the medium article [Working with datetime in Pandas DataFrame](https://towardsdatascience.com/working-with-datetime-in-pandas-dataframe-663f7af6c587)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %% [markdown]
# ### 1. Convert strings to datetime

# %% [markdown]
# #### Default arguments

# %%
df = pd.DataFrame({'date': ['3/10/2000', '3/11/2000', '3/12/2000'],
                   'value': [2, 3, 4]})
df['date'] = pd.to_datetime(df['date'])

# %%
df

# %% [markdown]
# #### Day first format

# %%
df = pd.DataFrame({'date': ['3/10/2000', '3/11/2000', '3/12/2000'],
                   'value': [2, 3, 4]})
df['date'] = pd.to_datetime(df['date'], dayfirst=True)

# %%
df

# %% [markdown]
# #### Custom format 

# %%
df = pd.DataFrame({'date': ['2016-6-10 20:30:0', 
                            '2016-7-1 19:45:30', 
                            '2013-10-12 4:5:1'],
                   'value': [2, 3, 4]})
df['date'] = pd.to_datetime(df['date'], format="%Y-%d-%m %H:%M:%S")

# %%
df

# %% [markdown]
# #### Speedup parsing with infer_datetime_format

# %%
df = pd.DataFrame({'date': ['3/11/2000', '3/12/2000', '3/13/2000'] * 1000 })
df.head()

# %%
# %timeit pd.to_datetime(df['date'], infer_datetime_format=True)

# %%
# %timeit pd.to_datetime(df['date'], infer_datetime_format=False)

# %% [markdown]
# #### Handle parsing error

# %%
df = pd.DataFrame({'date': ['3/10/2000', 'a/11/2000', '3/12/2000'],
                   'value': [2, 3, 4]})
df['date'] = pd.to_datetime(df['date'])

# %%
df['date'] = pd.to_datetime(df['date'], errors='ignore')
df

# %%
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df

# %% [markdown]
# ### 2. Assemble a datetime from multipleÂ columns

# %%
df = pd.DataFrame({'year': [2015, 2016],
                   'month': [2, 3],
                   'day': [4, 5]})

df['date'] = pd.to_datetime(df)

# %%
df

# %% [markdown]
# ### 3. Get year, month and day

# %%
df = pd.DataFrame({'name': ['Tom', 'Andy', 'Lucas'],
                 'DoB': ['08-05-1997', '04-28-1996', '12-16-1995']})
df['DoB'] = pd.to_datetime(df['DoB'])

# %%
df['year']= df['DoB'].dt.year
df['month']= df['DoB'].dt.month
df['day']= df['DoB'].dt.day
df

# %% [markdown]
# ### 4. Get the week of year, the day of week and leap year

# %%
df['week_of_year'] = df['DoB'].dt.week
df['day_of_week'] = df['DoB'].dt.dayofweek
df['is_leap_year'] = df['DoB'].dt.is_leap_year
df

# %%
dw_mapping={
    0: 'Monday', 
    1: 'Tuesday', 
    2: 'Wednesday', 
    3: 'Thursday', 
    4: 'Friday',
    5: 'Saturday', 
    6: 'Sunday'
} 
df['day_of_week_name']=df['DoB'].dt.weekday.map(dw_mapping)
df

# %% [markdown]
# ### 5. Get the age from the date of birth

# %%
today = pd.to_datetime('today')
df['age'] = today.year - df['DoB'].dt.year

df

# %%
# Year difference
today = pd.to_datetime('today')
diff_y = today.year - df['DoB'].dt.year
# Haven't had birthday
b_md = df['DoB'].apply(lambda x: (x.month,x.day) )
no_birthday = b_md > (today.month,today.day)

df['age'] = diff_y - no_birthday
df

# %% [markdown]
# ### 6. Improve performance by setting date column as theÂ index 

# %%
df = pd.read_csv('data/city_sales.csv',parse_dates=['date'])
df.info()

# %%
df = df.set_index(['date'])

# %%
df

# %% [markdown]
# ### 7. Select data with a specific year and perform aggregation

# %%
df.loc['2018']

# %%
df.loc['2018','num'].sum()

# %%
df['2018'].groupby('city').sum()

# %% [markdown]
# ### 8. Select data with a specific month or a specific day of the month

# %%
df.loc['2018-5']

# %%
df.loc['2018-5-1']

# %%
cond = df.index.month==2
df[cond]

# %% [markdown]
# ### 9. Select data between two dates

# %%
df.loc['2016' : '2018']

# %%
df.loc['2018-5-2 10' : '2018-5-2 11' ]

# %%
df.loc['2018-5-2 10:30' : '2018-5-2 10:45' ]

# %%
df.between_time('10:30','10:45')

# %% [markdown]
# ### 10. Handle missing values

# %%
df['rolling_sum'] = df.rolling(3).sum()
df.head()

# %%
df['rolling_sum_backfilled'] = df['rolling_sum'].fillna(method='backfill')
df.head()

# %% [markdown]
# ### That's it
# This is a notebook for the medium article [Working with datetime in Pandas DataFrame](https://towardsdatascience.com/working-with-datetime-in-pandas-dataframe-663f7af6c587)
# 
# Please check out article for instructions

# %%


