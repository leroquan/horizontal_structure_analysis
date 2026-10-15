import os
import pandas as pd
import numpy as np
import ast

import sys
sys.path.append('..//..//')
from utils_mitgcm import open_mitgcm_ds_from_config

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("lake_name", type=str)
args = parser.parse_args()
lake = args.lake_name

folder_path = rf"/storage/alplakes_test/{lake}_100m_2025"
input_folder = os.path.join(folder_path, "outputs_swirl", "eddy_catalogues_final")

date_range = [pd.to_datetime('2025-03-01'), pd.to_datetime('2026-03-01')]


# # Import catalogue
df_lake = pd.read_csv(os.path.join(input_folder, "lake_characteristics.csv"))
df_lake = df_lake.set_index('id', drop=False)
df_lake['date'] = pd.to_datetime(df_lake['date'])
df_lake = df_lake[df_lake['date'] >= date_range[0]]

df_lvl0 = pd.read_csv(os.path.join(input_folder, 'lvl0.csv'))
df_lvl0 = df_lvl0.set_index('id', drop=False)
df_lvl0['date'] = pd.to_datetime(df_lvl0['date'])
df_lvl0 = df_lvl0[df_lvl0['date'].between(*date_range, inclusive='left')].copy()

lake_mask = np.load(os.path.join(folder_path, "grid", "mask_lake.npy"))
depths = pd.read_csv(os.path.join(folder_path, "grid", "depths.csv"))

def to_array(x):
    # Catalogue CSVs use comma-separated floats, sometimes enclosed in brackets.
    if isinstance(x, str):
        x = x.strip()
        if x.startswith('[') or x.startswith('('):
            try:
                x = ast.literal_eval(x)
            except (ValueError, SyntaxError):
                # Also accept NumPy-style strings such as '[1 2 3]'.
                x = x.strip('[]()')
        if isinstance(x, str):
            x = np.fromstring(x.replace(',', ' '), sep=' ')
    values = np.atleast_1d(np.asarray(x).squeeze())
    if values.ndim != 1:
        raise ValueError(f'Expected a vector of cell indices, got shape {values.shape}')
    if np.issubdtype(values.dtype, np.integer):
        return values.astype(np.intp, copy=False)
    values = values.astype(float, copy=False)
    if not np.all(np.isfinite(values)) or np.any(values != np.floor(values)):
        raise ValueError('Eddy cell indices must be finite integers')
    return values.astype(np.intp)

df_lvl0['i_eddy_cells'] = df_lvl0['i_eddy_cells'].apply(to_array)
df_lvl0['j_eddy_cells'] = df_lvl0['j_eddy_cells'].apply(to_array)

# # Import MITgcm results

model = f'{lake}_2025'
mitgcm_config, ds = open_mitgcm_ds_from_config('..//..//config.json', model)

# # Peak of the radial mean tangential-velocity profile
# 
# For each eddy and depth, project cell-centred velocities onto the tangential
# direction about catalogue `(xc, yc)`. Group valid catalogue cells into radial
# bins `[k Δr, (k+1) Δr)` and average the **signed** tangential velocity within each
# bin. Select the largest **absolute bin mean**; positive means anticlockwise.
# Ties choose the innermost bin. The reported peak radius is the bin midpoint;
# the mean sampled radius and number of contributing cells are also saved.
# 
# Default `Δr = max(dx, dy)` (100 m for Zug). Bins need at least three valid
# cells by default; eddies with no eligible bin return NaNs. Adjust
# `radial_bin_width` and `min_bin_cells` in the calculation cell. The radius has
# bin-width resolution, and a peak in the outermost sampled bin does not establish
# an interior maximum. Bins use only cells belonging to the detected eddy;
# uneven or incomplete angular coverage can affect the means. The cell count
# is a sampling diagnostic, not a measure of angular coverage.
# 
# U/V are averaged from adjacent MITgcm faces only at eddy cells. Dry cells,
# centre cells, nonfinite velocities and unavailable outer faces are excluded.
# Dates match model timestamps exactly. This calculation uses the model velocity
# without background-current subtraction. Reads remain grouped by timestamp,
# with at most `n_workers` snapshots processed concurrently.
# 
# For the configured untiled Cartesian MDS outputs, the calculation reads each
# `3Dsnaps` file directly using xmitgcm metadata and memory mapping. This avoids
# repeated traversal of the full-year Dask graph. Omit `binary_config` when using
# a different dataset format.
# 

def regular_spacing(ds, name):
    values = np.asarray(ds[name].values, dtype=float)
    valid = values[np.isfinite(values) & (values > 0)]
    if not valid.size or not np.allclose(valid, valid[0], rtol=1e-5):
        raise ValueError(f'{name}: this calculation requires a regular Cartesian grid')
    return float(valid[0])


def eddy_velocity_profile(u, v, i, j, xc, yc, dx, dy):
    """Paired cell velocities and tangential projection about the eddy centre."""
    # Normalize scalar, list and CSV indices, including single-cell eddies.
    i, j = to_array(i), to_array(j)
    if i.shape != j.shape or i.ndim != 1:
        raise ValueError(f'Unpaired eddy indices: i shape={i.shape}, j shape={j.shape}; '
                         f'i sample={i[:5]}, j sample={j[:5]}')
    if np.any((i < 0) | (i >= u.shape[1]) | (j < 0) | (j >= u.shape[0])):
        raise IndexError('Eddy cell outside the model grid')
    u_cells, v_cells = u[j, i], v[j, i]
    x, y = (i - xc) * dx, (j - yc) * dy
    radius = np.hypot(x, y)
    azimuthal = np.full(radius.shape, np.nan)
    valid = (radius > 0) & np.isfinite(u_cells) & np.isfinite(v_cells)
    np.divide(x * v_cells - y * u_cells, radius, out=azimuthal, where=valid)
    return u_cells, v_cells, radius, azimuthal


def centred_velocity_slice(ds, time_index, depth_index):
    """Read one U/V slice, then centre it without xarray coordinate alignment."""
    raw_u = ds.UVEL.isel(time=time_index, Z=depth_index).transpose('YC', 'XG').values
    raw_v = ds.VVEL.isel(time=time_index, Z=depth_index).transpose('YG', 'XC').values
    ny, nx = ds.sizes['YC'], ds.sizes['XC']
    u, v = np.full((ny, nx), np.nan), np.full((ny, nx), np.nan)
    n_u, n_v = min(nx, raw_u.shape[1] - 1), min(ny, raw_v.shape[0] - 1)
    u[:, :n_u] = 0.5 * (raw_u[:, :n_u] + raw_u[:, 1:n_u + 1])
    v[:n_v, :] = 0.5 * (raw_v[:n_v, :] + raw_v[1:n_v + 1, :])
    wet = ds.hFacC.isel(Z=depth_index).transpose('YC', 'XC').values > 0
    u[~wet], v[~wet] = np.nan, np.nan
    return u, v


def radial_profile_maxima(lengths, radius, azimuthal, bin_width, min_bin_cells=3):
    """Peak |mean(v_theta)| in each eddy's sampled radial profile.

    Bins are [k*width, (k+1)*width). Average signed velocities first,
    then take the absolute value. Uniform Cartesian cells have equal area.
    Returns [absolute mean, signed mean, bin midpoint, cell count, mean radius].
    Ties choose the innermost eligible bin. No eligible bin gives all NaNs.
    Only catalogue cells contribute; this does not imply complete annuli.
    """
    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError('bin_width must be finite and positive')
    if (isinstance(min_bin_cells, bool) or
            not isinstance(min_bin_cells, (int, np.integer)) or min_bin_cells < 1):
        raise ValueError('min_bin_cells must be a positive integer')
    lengths = np.asarray(lengths, dtype=np.intp)
    radius, azimuthal = np.asarray(radius), np.asarray(azimuthal)
    if (lengths.ndim != 1 or np.any(lengths < 0) or radius.ndim != 1 or
            radius.shape != azimuthal.shape or lengths.sum() != len(radius)):
        raise ValueError('Unpaired profile arrays or invalid segment lengths')
    output = np.full((len(lengths), 5), np.nan)
    valid = np.isfinite(radius) & (radius > 0) & np.isfinite(azimuthal)
    if not valid.any():
        return output
    parents = np.repeat(np.arange(len(lengths)), lengths)[valid]
    bins = np.floor(radius[valid] / bin_width).astype(np.intp)
    # Sort by eddy and radius; unique groups avoid allocating empty radial bins.
    keys, inverse, counts = np.unique(
        np.column_stack((parents, bins)), axis=0, return_inverse=True, return_counts=True)
    means = np.bincount(inverse, weights=azimuthal[valid]) / counts
    mean_radius = np.bincount(inverse, weights=radius[valid]) / counts
    eligible = counts >= min_bin_cells
    if not eligible.any():
        return output
    keys, means = keys[eligible], means[eligible]
    counts, mean_radius = counts[eligible], mean_radius[eligible]
    speed = np.abs(means)
    starts = np.r_[0, np.flatnonzero(np.diff(keys[:, 0])) + 1]
    group_lengths = np.diff(np.r_[starts, len(keys)])
    maxima = np.maximum.reduceat(speed, starts)
    candidates = np.where(speed == np.repeat(maxima, group_lengths),
                          np.arange(len(keys)), len(keys))
    winners = np.minimum.reduceat(candidates, starts)
    output[keys[winners, 0]] = np.column_stack((
        speed[winners], means[winners], (keys[winners, 1] + 0.5) * bin_width,
        counts[winners], mean_radius[winners]))
    return output


df_lvl0_filtered = df_lvl0[df_lvl0['kinetic_energy_eddy_[MJ]'] > 0].copy()

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from time import perf_counter
from tqdm import tqdm


def compute_eddy_radial_maxima(frame, ds, dx, dy, n_workers=2,
                              radial_bin_width=None, min_bin_cells=3,
                              binary_config=None):
    """Read each timestamp once and centre U/V only at catalogue cells.

    Returns [absolute annular mean, signed mean, bin midpoint, count, mean radius].
    Empty/undersampled profiles remain NaN; ties select the innermost bin.
    Optional binary_config reads untiled Cartesian 3Dsnaps files directly.
    At most n_workers snapshots are held concurrently. Geometry and temporary
    cell arrays are allocated per depth group rather than for the whole year.
    """
    if isinstance(n_workers, bool) or not isinstance(n_workers, int) or n_workers < 1:
        raise ValueError('n_workers must be a positive integer')
    if radial_bin_width is None:
        radial_bin_width = max(dx, dy)
    # Validate bin settings even for an empty catalogue.
    radial_profile_maxima([], [], [], radial_bin_width, min_bin_cells)
    started = perf_counter()
    results = np.full((len(frame), 5), np.nan)
    if frame.empty:
        return results

    model_times = pd.DatetimeIndex(ds.time.values)
    if not model_times.is_unique:
        raise ValueError('Model timestamps must be unique')
    time_indices = model_times.get_indexer(pd.DatetimeIndex(frame['date']))
    if np.any(time_indices < 0):
        raise ValueError('Some catalogue dates are absent from the model dataset')
    depth_values = frame['depth_index'].to_numpy(dtype=float)
    if np.any(~np.isfinite(depth_values) | (depth_values != np.floor(depth_values)) |
              (depth_values < 0) | (depth_values >= ds.sizes['Z'])):
        raise ValueError('Invalid depth indices')
    depth_indices = depth_values.astype(np.intp)
    nx, ny = ds.sizes['XC'], ds.sizes['YC']
    centres_x = frame['xc'].to_numpy(dtype=float)
    centres_y = frame['yc'].to_numpy(dtype=float)

    # Reuse already parsed integer arrays without making another copy.
    i_arrays, j_arrays = [], []
    for eddy_id, i, j in zip(frame['id'], frame['i_eddy_cells'], frame['j_eddy_cells']):
        try:
            i, j = to_array(i), to_array(j)
            if i.shape != j.shape:
                raise ValueError(f'Unpaired index shapes: {i.shape}, {j.shape}')
            if np.any((i < 0) | (i >= nx) | (j < 0) | (j >= ny)):
                raise IndexError('Cell outside the model grid')
        except (ValueError, TypeError, IndexError) as exc:
            raise ValueError(f'Eddy id={eddy_id}: {exc}') from exc
        i_arrays.append(i)
        j_arrays.append(j)
    lengths = np.array([len(i) for i in i_arrays], dtype=np.intp)

    # Empty eddies retain NaN outputs and require no model reads.
    groups = {}
    for k in np.flatnonzero(lengths):
        groups.setdefault(int(time_indices[k]), {}).setdefault(
            int(depth_indices[k]), []).append(k)
    if not groups:
        return results
    time_groups = [
        (t, [(z, np.asarray(positions, dtype=np.intp))
             for z, positions in depth_groups.items()])
        for t, depth_groups in groups.items()
    ]
    wet = ds.hFacC.transpose('Z', 'YC', 'XC').values > 0
    # Exclude auxiliary grid coordinates from Dask snapshot evaluation.
    velocities = ds[['UVEL', 'VVEL']].reset_coords(drop=True)

    if binary_config is not None:
        from xmitgcm.utils import read_mds
        iterations = (model_times - pd.Timestamp(binary_config['ref_date'])).total_seconds().to_numpy() / binary_config['dt']
        if not np.allclose(iterations, np.rint(iterations), rtol=0, atol=1e-6):
            raise ValueError('Model timestamps do not map to integer MITgcm iterations')
        iterations = np.rint(iterations).astype(np.int64)

    def process_time(item):
        t, depth_groups = item
        unique_depths = np.array([z for z, _ in depth_groups], dtype=np.intp)
        if binary_config is None:
            snapshot = velocities.isel(time=t, Z=unique_depths).compute(
                scheduler='synchronous')
            raw_u = snapshot.UVEL.transpose('Z', 'YC', 'XG').values
            raw_v = snapshot.VVEL.transpose('Z', 'YG', 'XC').values
        else:
            # Read one untiled Cartesian MDS snapshot without traversing the
            # full-year Dask graph. Metadata determines field order and dtype.
            fields = read_mds(os.path.join(binary_config['datapath'], '3Dsnaps'),
                              iternum=int(iterations[t]), endian=binary_config['endian'],
                              use_dask=False, use_mmap=True)
            for name in ('UVEL', 'VVEL'):
                expected = (ds.sizes['Z'], ds.sizes['YC' if name == 'UVEL' else 'YG'],
                            ds.sizes['XG' if name == 'UVEL' else 'XC'])
                if fields[name].shape != expected:
                    raise ValueError(f'{name}: MDS shape does not match the dataset grid')
            # Match the loader's conversion to native float64 for big-endian data.
            dtype = np.float64 if binary_config['endian'] == '>' else None
            raw_u = np.asarray(fields['UVEL'][unique_depths], dtype=dtype)
            raw_v = np.asarray(fields['VVEL'][unique_depths], dtype=dtype)
        output_positions, output_values = [], []
        for slot, (z, positions) in enumerate(depth_groups):
            local_lengths = lengths[positions]
            ii = np.concatenate([i_arrays[k] for k in positions])
            jj = np.concatenate([j_arrays[k] for k in positions])
            x = (ii - np.repeat(centres_x[positions], local_lengths)) * dx
            y = (jj - np.repeat(centres_y[positions], local_lengths)) * dy
            radius = np.hypot(x, y)
            uc, vc = np.full(len(ii), np.nan), np.full(len(ii), np.nan)
            valid = (wet[z, jj, ii] & (radius > 0) &
                     (ii + 1 < raw_u.shape[2]) & (jj + 1 < raw_v.shape[1]))
            iv, jv = ii[valid], jj[valid]
            # Average in the source dtype, matching full-grid centring.
            uc[valid] = 0.5 * (raw_u[slot, jv, iv] + raw_u[slot, jv, iv + 1])
            vc[valid] = 0.5 * (raw_v[slot, jv, iv] + raw_v[slot, jv + 1, iv])
            valid &= np.isfinite(uc) & np.isfinite(vc)
            azimuthal = np.full(len(ii), np.nan)
            np.divide(x * vc - y * uc, radius, out=azimuthal, where=valid)
            block = radial_profile_maxima(
                local_lengths, radius, azimuthal, radial_bin_width, min_bin_cells)
            output_positions.append(positions)
            output_values.append(block)
        return np.concatenate(output_positions), np.concatenate(output_values)

    with tqdm(total=len(time_groups), desc='Processing timestamps', unit='time') as pbar:
        if n_workers == 1:
            for positions, block in map(process_time, time_groups):
                results[positions] = block
                pbar.update(1)
        else:
            # Bound queued work and snapshot memory; avoid nested Dask thread pools.
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                items = iter(time_groups)
                pending = set()
                for _ in range(min(n_workers, len(time_groups))):
                    pending.add(executor.submit(process_time, next(items)))
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        positions, block = future.result()
                        results[positions] = block
                        pbar.update(1)
                        item = next(items, None)
                        if item is not None:
                            pending.add(executor.submit(process_time, item))
    print(f'{len(frame):,} eddies / {len(time_groups):,} timestamps: '
          f'{perf_counter() - started:.2f} s ({n_workers} worker(s))')
    return results


dx = regular_spacing(ds, 'dxF')
dy = regular_spacing(ds, 'dyF')
columns = ['max_abs_radial_mean_azimuthal_velocity_[m/s]',
           'radial_mean_azimuthal_velocity_at_max_[m/s]',
           'radius_at_max_radial_mean_azimuthal_velocity_[m]',
           'n_cells_at_max_radial_mean_azimuthal_velocity',
           'mean_sample_radius_at_max_radial_mean_azimuthal_velocity_[m]']

# Radial bins have one grid-cell width; at least three valid cells per bin.
radial_bin_width = max(dx, dy)
min_bin_cells = 3
n_workers = 2

results = compute_eddy_radial_maxima(
    df_lvl0_filtered, ds, dx, dy, n_workers=n_workers,
    radial_bin_width=radial_bin_width, min_bin_cells=min_bin_cells,
    binary_config=mitgcm_config)
df_lvl0_filtered[columns] = results
df_lvl0_filtered[['id', 'date', 'depth_index'] + columns].head()

output_path = os.path.join(input_folder, f'radial_azimuthal_maxima.csv')
export_columns = ['id', 'date', 'depth_index', 'depth_[m]',
                  'xc', 'yc', 'rotation_direction'] + columns
df_lvl0_filtered[export_columns].to_csv(output_path, index=False)
print(f'Saved {len(df_lvl0_filtered):,} eddies to {output_path}')
print(f"Valid radial peaks: {df_lvl0_filtered[columns[0]].notna().sum():,}; "
      f"no eligible radial bin: {df_lvl0_filtered[columns[0]].isna().sum():,}")



