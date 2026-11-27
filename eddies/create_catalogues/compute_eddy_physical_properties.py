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
df_lvl0 = pd.read_csv(os.path.join(input_folder, 'lvl0.csv'))
df_lvl0 = df_lvl0.set_index('id', drop=False)
df_lvl0['date'] = pd.to_datetime(df_lvl0['date'])
df_lvl0 = df_lvl0[df_lvl0['date'].between(*date_range, inclusive='left')].copy()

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
    if np.issubdtype(values.dtype, np.integer):
        return values.astype(np.intp, copy=False)
    values = values.astype(float, copy=False)
    return values.astype(np.intp)

df_lvl0['i_eddy_cells'] = df_lvl0['i_eddy_cells'].apply(to_array)
df_lvl0['j_eddy_cells'] = df_lvl0['j_eddy_cells'].apply(to_array)

# # Import MITgcm results

model = f'{lake}_2025'
mitgcm_config, ds = open_mitgcm_ds_from_config('..//..//config.json', model)

# Level-0 eddy physical properties. The azimuthal peak uses only eddy cells;
# background properties use a two-cell-wide external annulus.

def regular_spacing(ds, name):
    values = np.asarray(ds[name].values, dtype=float)
    valid = values[np.isfinite(values) & (values > 0)]
    return float(valid[0])


def radial_profile_maxima(lengths, radius, azimuthal, bin_width, min_bin_cells=3):
    """Return [maximum absolute azimuthal velocity, radius at maximum]."""

    lengths = np.asarray(lengths, dtype=np.intp)
    radius, azimuthal = np.asarray(radius), np.asarray(azimuthal)
    output = np.full((len(lengths), 2), np.nan)

    valid = np.isfinite(radius) & (radius > 0) & np.isfinite(azimuthal)
    if not valid.any():
        return output

    parents = np.repeat(np.arange(len(lengths)), lengths)[valid]
    bins = np.floor(radius[valid] / bin_width).astype(np.intp)

    keys, inverse, counts = np.unique(
        np.column_stack((parents, bins)),
        axis=0, return_inverse=True, return_counts=True
    )

    means = np.bincount(inverse, weights=azimuthal[valid]) / counts

    eligible = counts >= min_bin_cells
    if not eligible.any():
        return output

    keys, means = keys[eligible], means[eligible]
    speed = np.abs(means)

    starts = np.r_[0, np.flatnonzero(np.diff(keys[:, 0])) + 1]
    group_lengths = np.diff(np.r_[starts, len(keys)])
    maxima = np.maximum.reduceat(speed, starts)

    candidates = np.where(
        speed == np.repeat(maxima, group_lengths),
        np.arange(len(keys)), len(keys)
    )
    winners = np.minimum.reduceat(candidates, starts)

    output[keys[winners, 0]] = np.column_stack((
        speed[winners],
        (keys[winners, 1] + 0.5) * bin_width
    ))

    return output


from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from time import perf_counter
from tqdm import tqdm
from scipy.ndimage import binary_erosion, binary_dilation, binary_fill_holes, map_coordinates


def wet_derivative(field, spacing, axis):
    """Central differences where possible, otherwise one-sided wet-cell differences."""
    valid = np.isfinite(field)
    prev = np.full(field.shape, np.nan)
    next_ = np.full(field.shape, np.nan)
    if axis == 1:
        prev[:, 1:] = field[:, :-1]
        next_[:, :-1] = field[:, 1:]
    else:
        prev[1:, :] = field[:-1, :]
        next_[:-1, :] = field[1:, :]
    both = np.isfinite(prev) & np.isfinite(next_)
    right = ~both & np.isfinite(next_)
    left = ~both & ~right & np.isfinite(prev)
    derivative = np.full(field.shape, np.nan)
    derivative[both] = (next_[both] - prev[both]) / (2 * spacing)
    derivative[right] = (next_[right] - field[right]) / spacing
    derivative[left] = (field[left] - prev[left]) / spacing
    derivative[~valid] = np.nan
    return derivative


def strict_center(field, xc, yc, valid):
    """Bilinear interpolation only when all contributing cells are valid."""
    point = np.array([[yc], [xc]])
    coverage = map_coordinates(valid.astype(float), point, order=1,
                               mode='constant', cval=0)[0]
    if coverage < 1 - 1e-10:
        return np.nan
    return map_coordinates(np.where(valid, field, 0), point, order=1,
                           mode='constant', cval=0)[0]


def eddy_base_metrics(i, j, xc, yc, temp, vort, strain, div, wet, all_eddy_cells):
    """Ten temperature and flow metrics, excluding other eddies from background."""
    mask = np.zeros(temp.shape, dtype=bool)
    mask[j, i] = True
    mask &= wet
    filled = binary_fill_holes(mask)
    boundary = mask & ~binary_erosion(filled)
    background = (binary_dilation(filled, iterations=2) & ~filled & wet
                  & ~all_eddy_cells)

    point_temp = strict_center(temp, xc, yc,
                               wet & np.isfinite(temp) & (temp != 0))
    point_vort = strict_center(vort, xc, yc, np.isfinite(vort) & wet)

    def mean_on(a, selection, exclude_zero=False):
        values = a[selection]
        values = values[np.isfinite(values) & ((values != 0) if exclude_zero else True)]
        return values.mean() if values.size else np.nan

    vvals = vort[mask]
    vvals = vvals[np.isfinite(vvals)]
    vmax = vvals[np.argmax(np.abs(vvals))] if vvals.size else np.nan
    return [point_temp, mean_on(temp, boundary, True), mean_on(temp, mask, True),
            mean_on(temp, background, True), mean_on(vort, mask), point_vort,
            vmax, mean_on(strain, mask), mean_on(div, mask),
            mean_on(strain, background)]


def compute_eddy_radial_maxima(frame, ds, dx, dy, n_workers=2,
                              radial_bin_width=None, min_bin_cells=3,
                              binary_config=None, n_output_columns=12):
    """Read each timestamp once and centre U/V only at catalogue cells.

    Returns two azimuthal metrics followed by ten physical metrics.
    Empty/undersampled profiles remain NaN; ties select the innermost bin.
    Optional binary_config reads untiled Cartesian 3Dsnaps files directly.
    At most n_workers snapshots are held concurrently. Geometry and temporary
    cell arrays are allocated per depth group rather than for the whole year.
    """
    if radial_bin_width is None:
        radial_bin_width = max(dx, dy)
    started = perf_counter()
    results = np.full((len(frame), n_output_columns), np.nan)
    if frame.empty:
        return results

    model_times = pd.DatetimeIndex(ds.time.values)
    time_indices = model_times.get_indexer(pd.DatetimeIndex(frame['date']))
    depth_values = frame['depth_index'].to_numpy(dtype=float)
    depth_indices = depth_values.astype(np.intp)
    nx, ny = ds.sizes['XC'], ds.sizes['YC']
    centres_x = frame['xc'].to_numpy(dtype=float)
    centres_y = frame['yc'].to_numpy(dtype=float)

    # Reuse already parsed integer arrays without making another copy.
    i_arrays, j_arrays = [], []
    for i, j in zip(frame['i_eddy_cells'], frame['j_eddy_cells']):
        i_arrays.append(to_array(i))
        j_arrays.append(to_array(j))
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
    velocities = ds[['UVEL', 'VVEL', 'THETA']].reset_coords(drop=True)

    if binary_config is not None:
        from xmitgcm.utils import read_mds
        iterations = (model_times - pd.Timestamp(binary_config['ref_date'])).total_seconds().to_numpy() / binary_config['dt']
        iterations = np.rint(iterations).astype(np.int64)

    def process_time(item):
        t, depth_groups = item
        unique_depths = np.array([z for z, _ in depth_groups], dtype=np.intp)
        if binary_config is None:
            snapshot = velocities.isel(time=t, Z=unique_depths).compute(
                scheduler='synchronous')
            raw_u = snapshot.UVEL.transpose('Z', 'YC', 'XG').values
            raw_v = snapshot.VVEL.transpose('Z', 'YG', 'XC').values
            raw_t = snapshot.THETA.transpose('Z', 'YC', 'XC').values
        else:
            # Read one untiled Cartesian MDS snapshot without traversing the
            # full-year Dask graph. Metadata determines field order and dtype.
            fields = read_mds(os.path.join(binary_config['datapath'], '3Dsnaps'),
                              iternum=int(iterations[t]), endian=binary_config['endian'],
                              use_dask=False, use_mmap=True)
            # Match the loader's conversion to native float64 for big-endian data.
            dtype = np.float64 if binary_config['endian'] == '>' else None
            raw_u = np.asarray(fields['UVEL'][unique_depths], dtype=dtype)
            raw_v = np.asarray(fields['VVEL'][unique_depths], dtype=dtype)
            raw_t = np.asarray(fields['THETA'][unique_depths], dtype=dtype)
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
            valid &= np.isfinite(uc) & np.isfinite(vc) & ((uc != 0) | (vc != 0))
            azimuthal = np.full(len(ii), np.nan)
            np.divide(x * vc - y * uc, radius, out=azimuthal, where=valid)
            block = radial_profile_maxima(
                local_lengths, radius, azimuthal, radial_bin_width, min_bin_cells)
            # Centre face velocities on the tracer grid for spatial derivatives.
            uu = np.full((ny, nx), np.nan)
            vv = np.full((ny, nx), np.nan)
            nu = min(nx, raw_u.shape[2] - 1)
            nv = min(ny, raw_v.shape[1] - 1)
            uu[:, :nu] = 0.5 * (raw_u[slot, :, :nu] + raw_u[slot, :, 1:nu + 1])
            vv[:nv, :] = 0.5 * (raw_v[slot, :nv, :] + raw_v[slot, 1:nv + 1, :])
            tt = np.where(wet[z], raw_t[slot], np.nan)
            uu[~wet[z]] = np.nan
            vv[~wet[z]] = np.nan
            du_dy = wet_derivative(uu, dy, axis=0)
            du_dx = wet_derivative(uu, dx, axis=1)
            dv_dy = wet_derivative(vv, dy, axis=0)
            dv_dx = wet_derivative(vv, dx, axis=1)
            vort = dv_dx - du_dy
            strain = np.hypot(du_dx - dv_dy, du_dy + dv_dx)
            div = du_dx + dv_dy
            zero_speed = (uu == 0) & (vv == 0)
            for field in (vort, strain, div):
                field[zero_speed] = np.nan

            # Union of all detected eddy cells at this timestamp and depth.
            all_eddy_cells = np.zeros((ny, nx), dtype=bool)
            all_eddy_cells[jj, ii] = True
            metrics = np.array([
                eddy_base_metrics(i_arrays[k], j_arrays[k], centres_x[k], centres_y[k],
                                  tt, vort, strain, div, wet[z], all_eddy_cells)
                for k in positions
            ])
            output_positions.append(positions)
            output_values.append(np.column_stack((block, metrics)))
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

df_lvl0_filtered = df_lvl0[df_lvl0['kinetic_energy_eddy_[MJ]'] > 0].copy()

dx = regular_spacing(ds, 'dxF')
dy = regular_spacing(ds, 'dyF')
columns = ['max_az_velocity_[m/s]', 'radius_max_az_vel_[m]',
           'T_center_[degC]', 'T_outer_[degC]', 'T_mean_[degC]',
           'T_background_[degC]', 'vorticity_mean_[1/s]',
           'vorticity_center_[1/s]', 'vorticity_max_[1/s]',
           'strain_mean_[1/s]', 'divergence_mean_[1/s]',
           'strain_background_[1/s]']

# Radial bins have one grid-cell width; at least three valid cells per bin.
radial_bin_width = max(dx, dy)
min_bin_cells = 3
n_workers = 2

results = compute_eddy_radial_maxima(
    df_lvl0_filtered, ds, dx, dy, n_workers=n_workers,
    radial_bin_width=radial_bin_width, min_bin_cells=min_bin_cells,
    binary_config=mitgcm_config, n_output_columns=len(columns))
df_lvl0_filtered[columns] = results

output_path = os.path.join(input_folder, f'eddy_physical_properties.csv')
export_columns = ['id', 'date', 'depth_index', 'depth_[m]',
                  'xc', 'yc', 'rotation_direction'] + columns
df_lvl0_filtered[export_columns].to_csv(output_path, index=False)
print(f'Saved {len(df_lvl0_filtered):,} eddies to {output_path}')