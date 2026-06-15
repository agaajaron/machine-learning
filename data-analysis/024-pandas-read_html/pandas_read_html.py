# %% [markdown]
# # Pandas read_html()
# 
# This is a notebook for the medium article [Pandas read_html](https://bindichen.medium.com/all-pandas-read-html-you-should-know-for-scraping-data-from-html-tables-a3cbb5ce8274)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %%
import pandas as pd
from IPython.display import display_html

# %% [markdown]
# ## 1. Read an HTML table from a string

# %%
html_string = """
<table>
  <thead>
    <tr>
      <th>date</th>
      <th>name</th>
      <th>year</th>
      <th>cost</th>
      <th>region</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>2020-01-01</td>
      <td>Jenny</td>
      <td>1998</td>
      <td>0.2</td>
      <td>South</td>
    </tr>
    <tr>
      <td>2020-01-02</td>
      <td>Alice</td>
      <td>1992</td>
      <td>-1.34</td>
      <td>East</td>
    </tr>
    <tr>
      <td>2020-01-03</td>
      <td>Tomas</td>
      <td>1982</td>
      <td>1.00023</td>
      <td>South</td>
    </tr>
  </tbody>
</table>
"""

# Display the HTML representation
display_html(html_string, raw=True)

# %% [markdown]
# ### Read html string into a list of DataFrames

# %%
dfs = pd.read_html(html_string)
# Result is not a Pandas DataFrame
dfs

# %%
# Result is a Python list
type(dfs)

# %%
# Use index to get the table
dfs[0]

# %%
dfs[0].info()

# %% [markdown]
# ## 2. Reading tables from a URL

# %%
URL = 'https://en.wikipedia.org/wiki/London'

dfs = pd.read_html(URL)

print(f'Total tables: {len(dfs)}')

# %%
dfs[6]

# %% [markdown]
# ## 3. Reading tables from a file

# %%
file_path = 'html_string.txt'
with open(file_path, 'r') as f:
    dfs = pd.read_html(f.read())

dfs[0]

# %% [markdown]
# ## 4. Parsing date columns using `parse_dates`

# %%
dfs = pd.read_html(html_string, parse_dates=['date'])

# %%
dfs[0]

# %%
dfs[0].info()

# %% [markdown]
# ## 5. Converting values with `converters`

# %%
html_string = """
<table>
  <tr>
    <th>ID</th>
    <th>date</th>
    <th>name</th>
    <th>year</th>
    <th>cost</th>
    <th>region</th>
  </tr>
  <tr>
    <td>0001</td>
    <td>2020-01-01</td>
    <td>Jenny</td>
    <td>1998</td>
    <td>0.2</td>
    <td>South</td>
  </tr>
  <tr>
    <td>0002</td>
    <td>2020-01-02</td>
    <td>Alice</td>
    <td>1992</td>
    <td>-1.34</td>
    <td>East</td>
  </tr>
  <tr>
    <td>0003</td>
    <td>2020-01-03</td>
    <td>Tomas</td>
    <td>1982</td>
    <td>1.00023</td>
    <td>South</td>
  </tr>
</table>
"""

# Display the HTML representation
display_html(html_string, raw=True)

# %%
dfs = pd.read_html(html_string, converters={
    'ID': str,
    'year': int,
    'cost': float,
})

# %%
dfs[0]

# %%
dfs[0].info()

# %% [markdown]
# ## 6. MultiIndex, header, and index column

# %%
html_string = """
<table>
  <thead>
    <tr>
      <th colspan="5">Year 2020</th>
    </tr>
    <tr>
      <th>date</th>
      <th>name</th>
      <th>year</th>
      <th>cost</th>
      <th>region</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>2020-01-01</td>
      <td>Jenny</td>
      <td>1998</td>
      <td>1.2</td>
      <td>South</td>
    </tr>
    <tr>
      <td>2020-01-02</td>
      <td>Alice</td>
      <td>1992</td>
      <td>-1.34</td>
      <td>East</td>
    </tr>
  </tbody>
</table>
"""

# Display the HTML representation
display_html(html_string, raw=True)

# %%
# It creates MultiIndex because multiple rows in <thead>
dfs = pd.read_html(html_string)
dfs[0]

# %%
# Specify a header row:
dfs = pd.read_html(html_string, header=1)
dfs[0]

# %%
# Specify a index column
dfs = pd.read_html(html_string, header=1, index_col=0)
dfs[0]

# %% [markdown]
# ## 7. Matching a table with `match` argument

# %%
# table with caption
html_string = """
<table id="report">
  <caption>2020 report</caption>
  <thead>
    <tr>
      <th>date</th>
      <th>name</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>2020-01-01</td>
      <td>Jenny</td>
    </tr>
    <tr>
      <td>2020-01-02</td>
      <td>Alice</td>
    </tr>
  </tbody>
</table>

<table>
  <caption>Average income</caption>
  <thead>
    <tr>
      <th>name</th>
      <th>income</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Tom</td>
      <td>200</td>
    </tr>
    <tr>
      <td>James</td>
      <td>300</td>
    </tr>
  </tbody>
</table>
"""
# Display the HTML representation
display_html(html_string, raw=True)

# %%
# matching caption
dfs = pd.read_html(html_string, match='2020 report')
print(len(dfs))

# %%
dfs[0]

# %%
# matching value
dfs = pd.read_html(html_string, match='James')
print(len(dfs))

# %%
dfs[0]

# %% [markdown]
# ## 8. Filter talbe with `attrs` 

# %%
dfs = pd.read_html(html_string, attrs={'id': 'report'})

# %%
dfs[0]

# %% [markdown]
# ## 9. Working with missingÂ values

# %%
html_string = """
<table>
  <tr>
    <th>date</th>
    <th>name</th>
    <th>year</th>
    <th>cost</th>
    <th>region</th>
  </tr>
  <tr>
    <td>2020-01-01</td>
    <td>Jenny</td>
    <td>1998</td>
    <td>1.2</td>
    <td>South</td>
  </tr>
  <tr>
    <td>2020-01-02</td>
    <td>Alice</td>
    <td>1992</td>
    <td></td>
    <td>East</td>
  </tr>
  <tr>
    <td>2020-01-03</td>
    <td>Tomas</td>
    <td>1982</td>
    <td></td>
    <td>South</td>
  </tr>
</table>
"""

# Display the HTML representation
display_html(html_string, raw=True)

# %%
# By default, all empty strings are treated as missing values and read as NaN
dfs = pd.read_html(html_string)
dfs[0]

# %%
# To keep empty string
dfs = pd.read_html(html_string, keep_default_na=False)
dfs[0]

# %%
html_string = """
<table>
  <tr>
    <th>date</th>
    <th>name</th>
    <th>year</th>
    <th>cost</th>
    <th>region</th>
  </tr>
  <tr>
    <td>2020-01-01</td>
    <td>Jenny</td>
    <td>1998</td>
    <td>1.2</td>
    <td>South</td>
  </tr>
  <tr>
    <td>2020-01-02</td>
    <td>Alice</td>
    <td>1992</td>
    <td>?</td>
    <td>East</td>
  </tr>
  <tr>
    <td>2020-01-03</td>
    <td>Tomas</td>
    <td>1982</td>
    <td>&</td>
    <td>South</td>
  </tr>
</table>
"""

# Display the HTML representation
display_html(html_string, raw=True)

# %%
# other character representations for missing values
dfs = pd.read_html(html_string, na_values=['?', '&'])
dfs[0]

# %%


# %%


