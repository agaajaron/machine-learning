# %% [markdown]
# # Pandas merge
# 
# This is a notebook for the medium article [All the Pandas merge() you should know for combining datasets](https://bindichen.medium.com/all-the-pandas-merge-you-should-know-for-combining-datasets-526b9ecaf184)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd

# %%
df_customer = pd.DataFrame({
    'id': [1,2,3,4],
    'name': ['Tom', 'Jenny', 'James', 'Dan'],
})
df_customer

# %%
df_info = pd.DataFrame({
    'id': [2,3,4,5],
    'age': [31,20,40,70],
    'sex': ['F', 'M', 'M', 'F']
})
df_info

# %% [markdown]
# ## 1. Without any key column

# %%
pd.merge(df_customer, df_info)

# %%
# equivlant to 
df_customer.merge(df_info)

# %% [markdown]
# ## 2. Specifying key columns using argument `on`

# %%
# Single key columns
pd.merge(df_customer, df_info, on='id')

# %%
# with multiple key columns
df_order = pd.DataFrame({
    'id': [2,3,4,5],
    'name': ['Jenny', 'James', 'Dan', 'leo'],
    'quantity': [2,4,6,10]
})


pd.merge(df_customer, df_order, on=['id','name'])

# %% [markdown]
# ## 3. Using `left_on` and `right_on` 

# %%
df_info_2 = pd.DataFrame({
    'customer_id': [2,3,4,5],
    'age': [31,20,40,70],
    'sex': ['F', 'M', 'M', 'F']
})
df_info_2

# %%
pd.merge(df_customer, df_info_2, left_on='id', right_on='customer_id')

# %% [markdown]
# ## 4. Join option `how`

# %%
df_customer = pd.DataFrame({
    'id': [1,2,3,4],
    'name': ['Tom', 'Jenny', 'James', 'Dan'],
})


df_info = pd.DataFrame({
    'id': [2,3,4,5],
    'age': [31,20,40,70],
    'sex': ['F', 'M', 'M', 'F']
})


# %%
df_customer

# %%
df_info

# %% [markdown]
# ### 4.1 inner

# %%
pd.merge(df_customer, df_info, how='inner', on='id')
# pd.merge(df_customer, df_info, on='id')

# %% [markdown]
# ### 4.2 left

# %%
pd.merge(df_customer, df_info, how='left', on='id')

# %% [markdown]
# ### 4.3 right

# %%
pd.merge(df_customer, df_info, how='right', on='id')

# %% [markdown]
# ### 4.4 outer

# %%
pd.merge(df_customer, df_info, how='outer', on='id')

# %% [markdown]
# ## 5. Using `validate` to avoid invalid records

# %%
df_customer = pd.DataFrame({
    'id': [1,2,3,4],
    'name': ['Tom', 'Jenny', 'James', 'Dan'],
})

df_order_2 = pd.DataFrame({
    'id': [2,2,4,4],
    'product': ['A', 'B' ,'A', 'C'],
    'quantity': [31, 21, 20,40],
    'date': pd.date_range('2019-02-24', periods=4, freq='D')
})

# %%
df_order_2

# %%
pd.merge(df_customer, df_order_2, how='left', on='id')

# %%
df_customer = pd.DataFrame({
    'id': [1,2,3,4],
    'name': ['Tom', 'Jenny', 'James', 'Dan'],
})


df_info = pd.DataFrame({
    'id': [2,2,3,4,5],
    'age': [31,21, 20,40,70],
    'sex': ['F', 'F' ,'M', 'M', 'F']
})


# %%
pd.merge(df_customer, df_info, how='left', on='id')

# %%
pd.merge(df_name, df_info, how='left', on='id', validate='1:1')

# %%


