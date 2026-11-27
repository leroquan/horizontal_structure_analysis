# %%
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
import pandas as pd

sys.path.append('..//..//')
from utils_mitgcm import open_mitgcm_ds_from_config

# %%
lake = 'geneva'

# %%
model = f'{lake}_2025'
mitgcm_config, ds = open_mitgcm_ds_from_config('..//..//config.json', model)

# %%
grid_resolution = 100
ds['YC'] = np.arange(1, len(ds['YC']) + 1) * grid_resolution - grid_resolution / 2
ds['XC'] = np.arange(1, len(ds['XC']) + 1) * grid_resolution - grid_resolution / 2
ds['YG'] = np.arange(0, len(ds['YG'])) * grid_resolution
ds['XG'] = np.arange(0, len(ds['XG'])) * grid_resolution

# %%
ds.THETA.where(ds.THETA != 0, np.nan).isel(time=0, Z=0).plot()

# %%
mean_profiles = ds.THETA.where(ds.THETA != 0, np.nan).mean(dim=['XC','YC'])

# %%
output_path = Path(f'/storage/alplakes_test/{lake}_100m_2025/global_analyses/temperature_profiles.csv')
output_path.parent.mkdir(parents=True, exist_ok=True)

# %%
df = pd.DataFrame(data=mean_profiles.values, 
                  index=mean_profiles.time.values, 
                  columns=mean_profiles.Z.values)

# %%
df.to_csv(output_path)

# %%



