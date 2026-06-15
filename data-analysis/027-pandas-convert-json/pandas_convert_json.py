# %% [markdown]
# # Pandas convert JSON into a DataFrame
# 
# This is a notebook for the medium article [How to convert JSON into a Pandas DataFrame?](https://bindichen.medium.com/how-to-convert-json-into-a-pandas-dataframe-100b2ae1e0d8)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd

# %% [markdown]
# ## 1. Reading simple JSON from a local file

# %%
df = pd.read_json('data/simple.json')
df

# %%
df.info()

# %% [markdown]
# ## 2. Reading simple JSON from a URL

# %%
URL = 'http://raw.githubusercontent.com/BindiChen/machine-learning/master/data-analysis/027-pandas-convert-json/data/simple.json'
df = pd.read_json(URL)
df

# %%
df.info()

# %% [markdown]
# ## 3. Flattening nested list from JSON object

# %%
df = pd.read_json('data/nested_list.json')
df

# %%
import json
# load data using Python JSON module
with open('data/nested_list.json','r') as f:
    data = json.loads(f.read())
    
# Flatten data
df_nested_list = pd.json_normalize(data, record_path =['students'])
df_nested_list

# %%
# To include school_name and class
df_nested_list = pd.json_normalize(
    data, 
    record_path =['students'], 
    meta=['school_name', 'class']
)
df_nested_list

# %% [markdown]
# ## 4. Flattening nested list and dict from JSON object

# %%
# Getting ValueError when using read_json()
df = pd.read_json('data/nested_mix.json')
df

# %%
import json
# load data using Python JSON module
with open('data/nested_mix.json','r') as f:
    data = json.loads(f.read())
    
# Normalizing data
df = pd.json_normalize(data, record_path =['students'])
df

# %%
# Normalizing data
df = pd.json_normalize(
    data, 
    record_path =['students'], 
    meta=[
        'class',
        ['info', 'president'], 
        ['info', 'contacts', 'tel']
    ]
)
df

# %% [markdown]
# ## 5. Extracting a value from deeply nested JSON

# %%
df = pd.read_json('data/nested_deep.json')
df

# %%
type(df['students'][0])

# %%
from glom import glom
df['students'].apply(lambda row: glom(row, 'grade.math'))

# %%


# %%


