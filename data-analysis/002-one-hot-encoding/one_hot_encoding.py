# %% [markdown]
# # One-hot encoding
# 
# This is a notebook for the medium article [What is One-Hot Encoding and how to use Pandas get_dummies function](https://medium.com/@bindiatwork/what-is-one-hot-encoding-and-how-to-use-pandas-get-dummies-function-922eb9bd4970)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd

def load_data():
    return pd.read_csv('data/train.csv')

df = load_data()
df.head()

# %% [markdown]
# ### 1. Creating a One-Hot encoding

# %%
pd.get_dummies(df.Sex)

# %% [markdown]
# ### 2. Creating a Dummy encoding

# %%
pd.get_dummies(df.Sex, drop_first=True)

# %% [markdown]
# ### 3. Appending prefix to column names
# 

# %%
pd.get_dummies(df.Sex, prefix='Sex')

# %% [markdown]
# ### 4. For a variable with more than two possible values
# 

# %%
df.Embarked.value_counts()

# %%
pd.get_dummies(df.Embarked, prefix='Embarked')

# %% [markdown]
# ### 5. Attach dummies to the dataframe

# %%
embarked_dummies = pd.get_dummies(df.Embarked, prefix='Embarked')
df = pd.concat([df, embarked_dummies], axis=1)

# %%
df.head()

# %% [markdown]
# ### 6. Pass a dataframe

# %%
df = load_data() # reset dataframe
df = pd.get_dummies(df, columns=['Sex', 'Embarked'])

# %%
df.head()

# %% [markdown]
# ## Thanks for reading
# 
# This is a notebook for the medium article [What is One-Hot Encoding and how to use Pandas get_dummies function](https://medium.com/@bindiatwork/what-is-one-hot-encoding-and-how-to-use-pandas-get-dummies-function-922eb9bd4970)
# 
# Please check out article for instructions

# %%


