# %% [markdown]
# # Creating conditional columns on Pandas with Numpy select() and where() methods
# 
# This is a notebook for the medium article [Creating conditional columns on Pandas with Numpy select() and where() methods](https://bindichen.medium.com/creating-conditional-columns-on-pandas-with-numpy-select-and-where-methods-8ee6e2dbd5d5)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
import numpy as np

# %% [markdown]
# ## 1. Creating a conditional column from 2Â datasets

# %%
df = pd.DataFrame({
    'fruit': ['Apple', 'Banana', 'Apple', 'Banana'],
    'supplier': ['T & C Bro', 'T & C Bro', 'JM Wholesales', 'JM Wholesales'],
    'weight (kg)': [1000,2000,3000,4000],
    'customer_rating': [4.8,3.2, 4.2, 4.3]
})

# %%
df

# %%
tc_price = pd.DataFrame({
    'fruit': ['Apple', 'Banana', 'Orange', 'Pineapple'],
    'price (kg)': [1.1, 2, 2.9, 3.1]
})

# %%
tc_price

# %%
jm_price = pd.DataFrame({
    'fruit': ['Apple', 'Banana', 'Orange', 'Pineapple'],
    'price (kg)': [1.2, 1.8, 4, 6]
})

# %%
jm_price

# %%
df = df.set_index('fruit')
df

# %%
tc_price = tc_price.set_index('fruit')
tc_price

# %%
jm_price = jm_price.set_index('fruit')
jm_price

# %%
df['price (kg)'] = np.where(
    df['supplier'] == 'T & C Bro', 
    tc_price.loc[df.index]['price (kg)'], 
    jm_price.loc[df.index]['price (kg)'],
)
df

# %% [markdown]
# ## 2. Creating a conditional column from 3Â datasets

# %%
df_3 = pd.DataFrame({
    'fruit': ['Apple', 'Banana', 'Apple', 'Banana', 'Apple', 'Banana'],
    'supplier': ['T & C Bro', 'T & C Bro', 'JM Wholesales', 'JM Wholesales', 'Star Ltd.', 'Star Ltd.'],
    'buy (kg)': [1000,2000,3000,4000, 2000, 1500],
    'customer_rating': [4.8,3.2, 4.2, 4.3, 5, 4.8]
})

# %%
df_3

# %%
df_price = pd.DataFrame({
    'fruit': ['Apple', 'Banana', 'Orange', 'Pineapple'],
    'T & C Bro': [1.1, 2, 2.9, 3.1],
    'JM Wholesales': [1.2, 1.8, 4, 6],
    'Star Ltd.': [0.9, 1.5, 3.8, 5.5]
})

# %%
df_price

# %%
df_3 = df_3.set_index('fruit')

# %%
df_3

# %%
df_price = df_price.set_index('fruit')

# %%
df_price

# %%
args = df_price.loc[df_3.index]

conds = [
    df_3['supplier'] == 'T & C Bro', 
    df_3['supplier'] == 'JM Wholesales', 
    df_3['supplier'] == 'Star Ltd.',
]

choices = [args['T & C Bro'], args['JM Wholesales'], args['Star Ltd.']]


df_3['price (kg)'] = np.select(conds, choices)
df_3

# %%


