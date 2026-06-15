# %% [markdown]
# # 7 setups you should include at the beginning of a data science project
# 
# This is a notebook for the medium article [7 setups you should include at the beginning of a data science project](https://medium.com/@bindiatwork/7-setups-you-should-include-at-the-beginning-of-a-data-science-project-8232ab10a1ec)
# 
# Please check out article for instructions
# 
# **License**: [BSD 2-Clause](https://opensource.org/licenses/BSD-2-Clause)

# %% [markdown]
# ## Dataset Preparation

# %%
import pandas as pd
import numpy as np

def load_data():
    return pd.read_csv('data/train.csv')

df = load_data()

# %%
df.head()

# %%
df.info()

# %% [markdown]
# ## 1. Ensure Python version

# %%
import sys
sys.version

# %%
# Python â‰¥3.7 is required
import sys
assert sys.version_info >= (3, 7)

# %% [markdown]
# ## 2. Ensure package version

# %%
import pandas as pd
pd.__version__

# %%
import tensorflow as tf
tf.__version__

# %%
# TensorFlow â‰¥2.0 is required
import tensorflow as tf
assert tf.__version__ >= "2.0"

# %% [markdown]
# ## 3. Avoid blurry image

# %%
import seaborn as sns
import matplotlib.pyplot as plt
# %matplotlib inline

# Default figure format png
sns.heatmap(df.isnull(), 
            yticklabels=False, 
            cbar=False, 
            cmap='viridis')

# %%
# %config InlineBackend.figure_format = 'retina'

sns.heatmap(df.isnull(), 
            yticklabels=False, 
            cbar=False, 
            cmap='viridis')

# %%
# %config InlineBackend.figure_format = 'svg'

sns.heatmap(df.isnull(), 
            yticklabels=False, 
            cbar=False, 
            cmap='viridis')

# %% [markdown]
# ## 4. Multiple Cell Outputs

# %%
from IPython.core.interactiveshell import InteractiveShell
InteractiveShell.ast_node_interactivity = "all"

# %%
df.head()
df.info()

# %% [markdown]
# ## 5. Keep output stable across runs

# %%
np.random.rand(4)

# %%
np.random.rand(4)

# %%
# reset seed
np.random.seed(0)
np.random.rand(4)

# %%
# reset seed
np.random.seed(0)
np.random.rand(4)

# %% [markdown]
# ## 6. Save plot locally

# %%
import os
# %matplotlib inline
import matplotlib.pyplot as plt

# Where to save the figures
PROJECT_ROOT_DIR = "."
SUB_FOLDER = "sub_folder"    # a sub-folder
IMAGES_PATH = os.path.join(PROJECT_ROOT_DIR, "images", SUB_FOLDER)

def save_fig(name, images_path=IMAGES_PATH, tight_layout=True, extension="png", resolution=300):
    if not os.path.isdir(images_path):
        os.makedirs(images_path)
    path = os.path.join(images_path, name + "." + extension)
    print("Saving figure:", name)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=extension, dpi=resolution)

# %%
df.plot()
save_fig('figure_name')

# %% [markdown]
# ## 7. Download and untar/unzip file

# %%
import os
import tarfile
import zipfile
import urllib
 
# Where to save the data
PROJECT_ROOT_DIR = "."
SUB_FOLDER = "group_name"
LOCAL_PATH = os.path.join(PROJECT_ROOT_DIR, "datasets", SUB_FOLDER)

def download(file_url, local_path = LOCAL_PATH):
    if not os.path.isdir(local_path):
        os.makedirs(local_path)
        
    # Download file
    print(">>> downloading ")
    filename = os.path.basename(file_url)
    file_local_path = os.path.join(local_path, filename)
    urllib.request.urlretrieve(file_url, file_local_path)
    
    # untar/unzip file 
    if filename.endswith("tgz") or filename.endswith("tar.gz"):
        print(">>> unpacking file:", filename)
        tar = tarfile.open(file_local_path, "r:gz")
        tar.extractall(path = local_path)
        tar.close()
    elif filename.endswith("tar"):
        tar = tarfile.open(file_local_path, "r:")
        tar.extractall(path = local_path)
        tar.close()
    elif filename.endwith("zip"):
        zip_file = zipfile.ZipFile(file_local_path)
        zip_file.extractall(path = local_path)
        zip_file.close()
    print("Done")

# %%
download("https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.tgz")

# %%


