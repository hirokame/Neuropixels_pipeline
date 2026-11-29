"""
Refactored modular data loading system that strictly adheres to dataset_config.json
and implements proper synchronization logic for Frame ID alignment.

Key principles:
1. No hardcoding of column names - always use config
2. Proper Frame ID synchronization (Event CSVs are truncated, DLC is complete)
3. Schema validation against config
4. Modular design - each data stream can be loaded independently
"""

import pandas as pd
import numpy as np
import h5py
import scipy.io as sio
from pathlib import Path
from typing import Dict, Optional, Any, Tuple, List
import json
import logging
from functools import lru_cache
try:  # spikeinterface is only needed for LFP loading; keep the other loaders importable without it
    import spikeinterface.full as si
    import spikeinterface.preprocessing as spre
except Exception:  # pragma: no cover
    si = None
    spre = None
from scipy.ndimage import convolve1d
from dataclasses import dataclass
from datetime import datetime
import warnings

def _read_bytes_tolerant(path, retries=4):
    """Read a whole file. Network shares (SMB on macOS) sometimes fail the final close() with
    EBADF after the data were read completely; that is harmless, so ignore it. Real read errors
    are retried with backoff and then raised."""
    import time
    last = None
    for attempt in range(retries + 1):
        f = None
        try:
            f = open(path, 'rb')
            data = f.read()
        except OSError as e:
            last = e
            time.sleep(2.0 * (attempt + 1))
            continue
        finally:
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass
        return data
    raise last


def _np_load(path, **kw):
    """np.load that survives a failing close() on network shares (see _read_bytes_tolerant)."""
    import io
    return np.load(io.BytesIO(_read_bytes_tolerant(path)), **kw)


# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def _dtype_matches(expected: str, actual: str) -> bool:
    """Check if dtypes match (with some flexibility)."""
    # Normalize dtypes
    dtype_map = {
        'int64': ['int64', 'int32', 'int'],
        'float64': ['float64', 'float32', 'float'],
        'bool': ['bool', 'bool_'],
        '<U4': ['<U4', 'object', 'str'],
    }
    for key, variants in dtype_map.items():
        if expected in variants and actual in variants:
            return True
    return expected == actual


class DataStreamLoader:
    """
    Base class for loading individual data streams.
    Reference base_path for resolving relative paths if needed.
    """
    def __init__(self, base_path: Path):
        self.base_path = Path(base_path)
    
    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if p.is_absolute():
            return p
        return self.base_path / p

class SpikeDataLoader(DataStreamLoader):
    """
    Load spike data from Kilosort output.

    After load(): self.rescued_ids = cluster ids relabelled good by the sparse-unit rescue (empty set if
    use_rescued=False); self.amplitude_fallback = True if the session needed the amplitude-scale fallback.
    """
    rescued_ids: set = set()
    amplitude_fallback: bool = False
    def load(self, kilosort_dir: Path, include_mua: bool = False, use_rescued: bool = False) -> Dict[str, np.ndarray]:
        """
        Load spike times and clusters directly from kilosort directory.
        
        Args:
            kilosort_dir: Path to kilosort output directory
            include_mua: If False (default) keep only BombCell 'good' units (unitType == 1).
                If True also keep multi-unit clusters (unitType == 2). MUA must not be
                treated as single units in tuning / cell-type analyses.
            use_rescued: If True and BombCell.m wrote 'templates._bc_unit_labels_rescued.tsv', use its
                'unitType_rescued' column: MUA that failed ONLY the refractory estimate and have a tiny
                plain ISI-violation fraction (sparse, bursty MSNs) count as good.
        
        Returns:
            Dict with keys: 'spike_times_sec', 'spike_clusters', 'unique_clusters'
        """
        if not kilosort_dir or not kilosort_dir.exists():
            raise FileNotFoundError(f"Kilosort directory not found: {kilosort_dir}")
        
        # 1. Load Spike Times (Strictly spike_seconds_adj.npy)
        spike_times_path = kilosort_dir / "spike_seconds_adj.npy"
        if not spike_times_path.exists():
             raise FileNotFoundError(f"spike_seconds_adj.npy not found in {kilosort_dir}")
             
        spike_times = _np_load(spike_times_path)
        spike_times_sec = spike_times.flatten()

        # 2. Load Clusters
        spike_clusters_path = kilosort_dir / "spike_clusters.npy"
        if not spike_clusters_path.exists():
            raise FileNotFoundError(f"spike_clusters.npy not found in {kilosort_dir}")
            
        spike_clusters = _np_load(spike_clusters_path)
        spike_clusters = spike_clusters.flatten()
        unique_clusters = np.unique(spike_clusters)
        
        logger.info(f"Loaded {len(spike_times_sec)} spikes from {len(unique_clusters)} clusters")
        
        # 3. Load Unit Classification (if available)
        unit_types = {}
        classification_path = kilosort_dir / "unit_classification_rulebased.csv"
        if classification_path.exists():
            try:
                df_class = pd.read_csv(classification_path)
                if 'unit_id' in df_class.columns and 'cell_type' in df_class.columns:
                    unit_types = dict(zip(df_class['unit_id'], df_class['cell_type']))
            except Exception as e:
                logger.warning(f"Failed to load unit classification: {e}")

        # 4. Load Unit labels
        unit_labels = {}
        self.rescued_ids = set()
        self.amplitude_fallback = False
        labels_path = kilosort_dir.parent.parent / "kilosort4qMetrics" / "templates._bc_unit_labels.tsv"
        if labels_path.exists():
            try:
                df_labels = pd.read_csv(labels_path, sep='\t')
                if 'unitType' in df_labels.columns:
                    unit_labels = df_labels['unitType'].to_dict()
                rescued_path = labels_path.with_name("templates._bc_unit_labels_rescued.tsv")
                if use_rescued:
                    if rescued_path.exists():
                        df_r = pd.read_csv(rescued_path, sep='\t')
                        keys = (df_r['phy_clusterID'].astype(int) if 'phy_clusterID' in df_r.columns else df_r.index)
                        unit_labels = dict(zip(keys, df_r['unitType_rescued'].astype(int)))
                        rescued_set = set(keys[df_r['rescued'].astype(bool).values])
                        logger.info(f"Using rescued BombCell labels: {len(rescued_set)} MUA relabelled good")
                        # Amplitude-scale fallback. In some sessions BombCell's raw amplitude came out ~25x too
                        # small for every unit (median < 15 uV) while SNR stayed normal: an extraction / scaling
                        # failure, not a property of the units. Those sessions lost nearly all good units to the
                        # minAmplitude criterion. Here units that fail ONLY amplitude (or amplitude + the
                        # refractory estimate with a tiny plain ISI-violation fraction) are kept.
                        try:
                            qm_path = labels_path.with_name("templates._bc_qMetrics.parquet")
                            pr_path = labels_path.with_name("_bc_parameters._bc_qMetrics.parquet")
                            if qm_path.exists() and pr_path.exists():
                                Q = pd.read_parquet(qm_path); P = pd.read_parquet(pr_path).iloc[0]
                                base = pd.read_csv(labels_path, sep='\t')['unitType'].values
                                som = (base == 1) | (base == 2)
                                med_amp = float(np.nanmedian(Q['rawAmplitude'].values[som])) if som.any() else np.nan
                                if np.isfinite(med_amp) and med_amp < 15.0:
                                    ok_other = ((Q['nSpikes'] >= P['minNumSpikes']) &
                                                (Q['percentageSpikesMissing_gaussian'] <= P['maxPercSpikesMissing']) &
                                                (Q['presenceRatio'] >= P['minPresenceRatio']) &
                                                (Q['signalToNoiseRatio'] >= P['minSNR'])).values
                                    rpv_ok = (Q['fractionRPVs_estimatedTauR'] <= P['maxRPVviolations']).values
                                    isi_ok = (df_r['isiViolFrac'].values <= 0.005) if 'isiViolFrac' in df_r.columns else rpv_ok
                                    keep = (base == 2) & ok_other & (rpv_ok | isi_ok)
                                    n_add = 0
                                    for k, flag in zip(keys, keep):
                                        if flag and unit_labels.get(k) != 1:
                                            unit_labels[k] = 1; rescued_set.add(k); n_add += 1
                                    logger.error(f"BombCell raw amplitude looks broken in this session (median {med_amp:.1f} uV): "
                                                 f"ignoring the amplitude criterion, {n_add} extra units kept. "
                                                 f"Re-check raw waveform extraction for this session.")
                                    self.amplitude_fallback = True
                        except Exception as e:
                            logger.warning(f"Amplitude-scale fallback failed: {e}")
                        self.rescued_ids = rescued_set
                    else:
                        logger.warning("use_rescued=True but no rescued label file: re-run BombCell. Using strict labels.")
            except Exception as e:
                logger.warning(f"Failed to load unit labels: {e}")
        else:
            logger.warning("No unit labels available. Cannot filter by label 1 or 2. Using all units.")
        
        # --- Filter by unit_label == 1 or 2 ---
        if unit_labels:
            keep_labels = (1, 2) if include_mua else (1,)
            valid_clusters = {cid for cid, label in unit_labels.items() if label in keep_labels}
            
            # Mask the unique clusters
            unique_mask = np.isin(unique_clusters, list(valid_clusters))
            filtered_unique_clusters = unique_clusters[unique_mask]
            
            # Mask the spikes
            spike_mask = np.isin(spike_clusters, filtered_unique_clusters)
            filtered_spike_clusters = spike_clusters[spike_mask]
            filtered_spike_times = spike_times_sec[spike_mask]
            
            logger.info(
                f"Filtered to {len(filtered_unique_clusters)} valid units (BombCell labels {keep_labels}) "
                f"from {len(unique_clusters)} original units, and {len(filtered_spike_times)} spikes."
            )
            
            spike_clusters = filtered_spike_clusters
            spike_times_sec = filtered_spike_times
            unique_clusters = filtered_unique_clusters
        else:
            logger.warning("No unit labels available. Cannot filter by label 1 or 2. Using all units.")

        # 5. Load waveform metrics from template_metrics.csv (peak_to_valley in seconds → ms)
        waveform_metrics = {}
        template_metrics_path = kilosort_dir / "template_metrics.csv"
        if template_metrics_path.exists():
            try:
                df_tm = pd.read_csv(template_metrics_path)
                if 'unit_id' in df_tm.columns and 'peak_to_valley' in df_tm.columns:
                    for _, row in df_tm.iterrows():
                        cid = int(row['unit_id'])
                        waveform_metrics[cid] = {
                            'trough_to_peak_ms': row['peak_to_valley'] * 1000.0  # s → ms
                        }
            except Exception as e:
                logger.warning(f"Failed to load template_metrics.csv: {e}")

        return {
            'spike_times_sec': spike_times_sec,
            'spike_clusters': spike_clusters,
            'unique_clusters': unique_clusters,
            'unit_types': unit_types,
            'unit_labels': unit_labels,
            'waveform_metrics': waveform_metrics
        }


class DLCDataLoader(DataStreamLoader):
    """Load DLC (DeepLabCut) tracking data."""
    
    def load(self, dlc_path: Path) -> pd.DataFrame:
        """
        Load DLC H5 file directly from path.
        
        Args:
            dlc_path: Path to DLC H5 file
        
        Returns:
            DataFrame with MultiIndex columns (scorer, bodypart, coord)
        """
        if not dlc_path or not dlc_path.exists():
            raise FileNotFoundError(f"DLC file not found: {dlc_path}")
            
        try:
            df_dlc = pd.read_hdf(dlc_path)
        except Exception as e:
            raise IOError(f"Failed to load DLC file {dlc_path}: {e}")
        
        if not isinstance(df_dlc.columns, pd.MultiIndex):
             raise ValueError(f"DLC file {dlc_path.name} does not have MultiIndex columns")
             
        logger.info(f"Loaded DLC data with {len(df_dlc)} frames from {dlc_path.name}")
        return df_dlc
    
    def calculate_velocity(
        self, 
        df_dlc: pd.DataFrame,
        video_fs: int = 60,
        px_per_cm: float = 30.0,
        strobe_path: Optional[Path] = None,
        allow_fixed_rate_fallback: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate velocity from DLC data.
        
        Args:
            df_dlc: DLC DataFrame
            video_fs: Video frame rate (fallback)
            px_per_cm: Pixels per centimeter conversion
            strobe_path: Optional path to strobe times for accurate timing
        
        Returns:
            Tuple of (velocity, velocity_times)
        """
        from scipy.ndimage import gaussian_filter1d
        
        if isinstance(df_dlc.columns, pd.MultiIndex):
            scorer = df_dlc.columns.get_level_values(0).unique()[0]
        else:
            raise ValueError("DLC DataFrame must have MultiIndex columns")
        
        def _get_interp(bodypart):
            _x = df_dlc[(scorer, bodypart, 'x')].copy()
            _y = df_dlc[(scorer, bodypart, 'y')].copy()
            mask = df_dlc[(scorer, bodypart, 'likelihood')] < 0.8
            _x[mask], _y[mask] = np.nan, np.nan
            return _x.interpolate().ffill().bfill().values, _y.interpolate().ffill().bfill().values

        x_snout, y_snout = _get_interp('Snout')
        x_tail, y_tail = _get_interp('Tail')

        # Average x, y coordinates
        x = (x_snout + x_tail) / 2
        y = (y_snout + y_tail) / 2
        
        # Convert to cm and smooth
        x_cm = x / px_per_cm
        y_cm = y / px_per_cm
        x_cm_smooth = gaussian_filter1d(x_cm, sigma=2)
        y_cm_smooth = gaussian_filter1d(y_cm, sigma=2)
        
        # Try to load strobe times for accurate velocity calculation
        if strobe_path is None or not Path(strobe_path).exists():
            strobe_times = None
        else:
            strobe_times = _np_load(strobe_path).flatten()
        
        n_frames = len(x_cm_smooth)
        n_strobes = len(strobe_times) if strobe_times is not None else -1

        if strobe_times is not None and abs(n_strobes - n_frames) < 10:
            n = min(n_strobes, n_frames)
            strobe_times = strobe_times[:n]
            x_cm_smooth = x_cm_smooth[:n]
            y_cm_smooth = y_cm_smooth[:n]

            # Calculate dt and velocity
            dt = np.diff(strobe_times)
            dt[dt <= 0] = np.nan # Avoid division by zero

            dist = np.sqrt(np.diff(x_cm_smooth)**2 + np.diff(y_cm_smooth)**2)
            velocity = dist / dt
            velocity = np.nan_to_num(velocity, nan=0.0)

            velocity_times = strobe_times[:-1]
            logger.info(f"Calculated velocity for {len(velocity)} frames using strobe timestamps")
        else:
            if strobe_times is None:
                logger.warning("No strobe file — using fixed frame rate for velocity.")
            else:
                msg = (f"Large mismatch between DLC frames ({n_frames}) and strobe times ({n_strobes}): "
                       f"video time cannot be placed on the neural clock.")
                if not allow_fixed_rate_fallback:
                    raise ValueError(msg + " Pass allow_fixed_rate_fallback=True to use a fixed frame rate "
                                           "(velocity_times will then NOT be aligned to spikes).")
                logger.error(msg + " Using fixed frame rate: times are NOT aligned to spikes.")
                warnings.warn(msg, RuntimeWarning)
            # Fallback: uniform time axis at video_fs
            dt_fixed = 1.0 / video_fs
            dist = np.sqrt(np.diff(x_cm_smooth)**2 + np.diff(y_cm_smooth)**2)
            velocity = dist / dt_fixed
            velocity = np.nan_to_num(velocity, nan=0.0)
            velocity_times = np.arange(len(velocity)) * dt_fixed
            logger.info(f"Calculated velocity for {len(velocity)} frames using {video_fs} Hz fixed rate")

        return velocity, velocity_times

    @staticmethod
    def estimate_px_per_cm(df_dlc: pd.DataFrame, arena_cm: float, min_likelihood: float = 0.9) -> float:
        """Pixel scale from the explored extent of the arena (0.5-99.5 percentile of well-tracked points).

        Use this instead of the hard-coded 30 px/cm when the inner arena width is known. The animal's
        body parts reach the walls, so the explored extent approximates the inner width.
        """
        scorer = df_dlc.columns.get_level_values(0).unique()[0]
        xs, ys = [], []
        for bp in df_dlc.columns.get_level_values(1).unique():
            ok = df_dlc[(scorer, bp, 'likelihood')].values > min_likelihood
            xs.append(df_dlc[(scorer, bp, 'x')].values[ok]); ys.append(df_dlc[(scorer, bp, 'y')].values[ok])
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        ext = np.mean([np.diff(np.percentile(xs, [0.5, 99.5]))[0], np.diff(np.percentile(ys, [0.5, 99.5]))[0]])
        return float(ext / arena_cm)

    def get_movement_onsets(
        self,
        df_dlc: Optional[pd.DataFrame] = None,
        video_fs: int = 60,
        px_per_cm: float = 30.0,
        smoothing_window_sec: float = 0.1,
        threshold: float = 2.0,
        strobe_path: Optional[Path] = None,
    ) -> np.ndarray:
        """
        Detect movement onset times.
        
        Args:
            df_dlc: Optional DataFrame (if already loaded)
            strobe_path: Path to strobe times
        Returns:
            np.array: Times of movement onset (seconds)
        """
        velocity, velocity_times = self.calculate_velocity(df_dlc, video_fs=video_fs, px_per_cm=px_per_cm, strobe_path=strobe_path)
        
        if velocity is None or len(velocity) == 0:
            return np.array([])

        # Binning velocity
        session_duration = velocity_times.max()
        if smoothing_window_sec > 0:
             n_bins = int(np.ceil(session_duration / smoothing_window_sec))
             time_bins = np.arange(0, n_bins * smoothing_window_sec, smoothing_window_sec)
             
             velocity_binned = np.zeros(n_bins)
             for i in range(n_bins):
                 t_start, t_end = time_bins[i], time_bins[i] + smoothing_window_sec
                 mask = (velocity_times >= t_start) & (velocity_times < t_end)
                 if np.any(mask):
                     velocity_binned[i] = np.mean(velocity[mask])
        else:
            velocity_binned = velocity
            time_bins = velocity_times
            
        # Threshold detection
        is_moving = velocity_binned > threshold
        
        # Rising edges
        onsets_idx = np.where(np.diff(is_moving.astype(int)) == 1)[0] + 1
        
        if len(onsets_idx) == 0:
            logger.info("No movement onsets detected.")
            return np.array([])
            
        onset_times = time_bins[onsets_idx]
        logger.info(f"Detected {len(onset_times)} movement onsets (> {threshold} cm/s)")
        
        return onset_times

class EventDataLoader(DataStreamLoader):
    def load(
        self, 
        event_path: Path,
        sync_to_dlc: bool = True,
        dlc_data: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Load event CSV file with proper synchronization.
        
        Event CSVs are truncated. Row 0 might correspond to Frame 305.
        We must align by Frame ID (Index column), not row index.
        
        Args:
            event_path: Path to the event CSV
            sync_to_dlc: If True, reindex to match DLC length using Frame ID
            dlc_data: Optional DLC DataFrame to get full frame range
        
        Returns:
            DataFrame with proper Frame ID alignment
        """
        if not event_path or not event_path.exists():
            raise FileNotFoundError(f"Event file not found: {event_path}")
        
        # Load CSV
        event_df = pd.read_csv(event_path)
        index_col = 'Index'
        if event_df[index_col].duplicated().any():
            n_dupes = event_df[index_col].duplicated().sum()
            logger.warning(f"Found {n_dupes} duplicate Frame IDs in '{index_col}'")
            event_df = event_df.drop_duplicates(subset=[index_col], keep='last')

        event_df = event_df.set_index(index_col)
        
        if sync_to_dlc and dlc_data is not None:
            try:
                full_frame_range = pd.Index(range(len(dlc_data)), name=index_col)
                event_df = event_df.reindex(full_frame_range)
                n_nans_at_start = event_df.iloc[:500].isna().all(axis=1).sum()
                if n_nans_at_start > 0:
                    logger.info(
                        f"Event data reindexed. First {n_nans_at_start} frames are NaN "
                        f"(expected due to truncation)."
                    )
            except Exception as e:
                logger.warning(f"Could not sync to DLC: {e}. Using event data as-is.")
        else:
            logger.info("Event data loaded without DLC synchronization (dlc_data not provided)")
        
        return event_df
    
    def get_event_times(
        self, 
        event_df: pd.DataFrame,
        strobe_path: Optional[Path] = None,
        time_column: Optional[str] = "Index"
    ) -> np.ndarray:
        """
        Extract event times from event DataFrame.
        
        Args:
            event_df: Event DataFrame
            strobe_path: Path to strobe_seconds.npy
            time_column: Optional explicit time column name
        
        Returns:
            Array of event times
        """
        try:
            if strobe_path and strobe_path.exists():
                strobe_times = _np_load(strobe_path).flatten()
                
                # Retrieve indices: from columns first, else from the index itself
                if time_column in event_df.columns:
                    indices = event_df[time_column].values
                elif event_df.index.name == time_column:
                    indices = event_df.index.values
                else:
                    logger.warning(f"Time column '{time_column}' not found in columns or index.")
                    return np.array([])
                    
                valid_mask = (indices >= 0) & (indices < len(strobe_times))
                valid_indices = indices[valid_mask].astype(int)
                
                logger.info(f"Mapped {len(valid_indices)} events to strobe timestamps using '{time_column}'")
                return strobe_times[valid_indices]
        
        except Exception as e:
            logger.warning(f"Could not map events to strobe timestamps: {e}")
        
        return np.array([])

    def load_events_from_path(
        self, 
        file_path: Path,
        sync_to_dlc: bool = True,
        dlc_loader: Optional['DLCDataLoader'] = None,
        filter_onsets: bool = True
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        High-level method to load events from a file path.
        
        Args:
            file_path: Path to the event file
            sync_to_dlc: Whether to sync to DLC frames
            dlc_loader: Optional DLC loader instance
            filter_onsets: Whether to filter for event onsets (rising edges/changes)
            
        Returns:
            Tuple of (DataFrame, timestamps_array)
        """
        if not file_path or not file_path.exists():
            logger.warning(f"Event file not found: {file_path}")
            return pd.DataFrame(), np.array([])

        # 1. Load with sync
        try:
            dlc_data = None
            df = self.load(event_path=file_path, sync_to_dlc=False, dlc_data=None)
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return pd.DataFrame(), np.array([])
        # 2. Filter onsets
        if filter_onsets:
            df = self.detect_onsets(df)

        # 3. Get times
        try:
            # Attempt to find strobe file in standard location
            strobe_path = None
            if self.base_path:
                 potential_strobe = self.base_path / "kilosort4" / "sorter_output" / "strobe_seconds.npy"
                 if potential_strobe.exists():
                     strobe_path = potential_strobe
                 elif (self.base_path / "strobe_seconds.npy").exists():
                     strobe_path = self.base_path / "strobe_seconds.npy"
            
            times = self.get_event_times(df, strobe_path=strobe_path)
            if times is None:
                times = np.array([])
        except Exception as e:
            logger.warning(f"Could not extract times for {file_path}: {e}")
            times = np.array([])

        return df, times

    def infer_port_id(self, event_df: pd.DataFrame) -> pd.Series:
        """
        Infers port ID (1-4) for reward events based on Corner and Lick columns.
        Logic: Corner1-4 (presence) -> Lick1-4 (backup).

        Returns:
            pd.Series: Series of port IDs (1-4) for each time
        """
        # Initialize with 0 (unknown)
        port_ids = pd.Series(0, index=event_df.index)
        
        # 1. Check Corners (Priority)
        for i in range(1, 5):
            col = f'Corner{i}'
            if col in event_df.columns:
                # Mark rows where this corner is active and no port assigned yet
                is_active = pd.to_numeric(event_df[col], errors='coerce').fillna(0).astype(bool)
                mask = is_active & (port_ids == 0)
                port_ids[mask] = i
                
        # 2. Check Licks (Fallback)
        for i in range(1, 5):
            col = f'Lick{i}'
            if col in event_df.columns:
                is_active = pd.to_numeric(event_df[col], errors='coerce').fillna(0).astype(bool)
                mask = is_active & (port_ids == 0)
                port_ids[mask] = i
                
        return port_ids

    @staticmethod
    def detect_onsets(event_df: pd.DataFrame, target_column: Optional[str] = None) -> pd.DataFrame:
        """
        Filters dataframe to return only rows corresponding to state changes (onsets).
        Handles boolean (False->True) specific columns.
        """
        if event_df.empty:
            return event_df

        # 1. Target Column Logic (Priority)
        if target_column:
            if target_column in event_df.columns:
                 # Detect rising edge (0->1 or False->True)
                 vals = pd.to_numeric(event_df[target_column], errors='coerce').fillna(0)
                 onsets = (vals.diff() == 1) & (vals == 1)
                 return event_df[onsets]
            else:
                 logger.warning(f"Target column '{target_column}' not found.")

        # 2. Strict Column Detection
        df_filled = event_df.fillna(0)
        strict_columns = [
            'Corner1', 'Corner2', 'Corner3', 'Corner4',
            'Lick1', 'Lick2', 'Lick3', 'Lick4',
            'Water', 'CW', 'CCW'
        ]
        
        found_cols = [c for c in strict_columns if c in event_df.columns]

        if found_cols:
            vals = df_filled[found_cols].astype(int)
            onsets = (vals.diff().fillna(0) == 1).any(axis=1)
            return event_df[onsets]

        # 3. Fallback: Return as is
        return event_df

    def get_event_times_by_type(self, event_type_name: str, paths: Any, dlc_loader: Optional[DLCDataLoader] = None) -> np.ndarray:
        """
        High-level method to get timestamps for a specific event type.
        Handles 'corner', 'reward', 'reward_first', 'reward_second', 'licking'.
        
        Args:
            event_type_name: Name of event type
            paths: DataPaths object (duck-typed) containing file paths
            dlc_loader: Optional DLC loader for sync
            
        Returns:
            np.ndarray: Event timestamps in seconds
        """
        if event_type_name == 'movement_onset':
             if dlc_loader is None:
                 dlc_loader = DLCDataLoader(self.base_path)
             return dlc_loader.get_movement_onsets()

        event_times = None
        event_df = None

        # Check for pre-processed licking times
        if event_type_name in ['licking', 'licking_bout_start']:
            lick_npy = getattr(paths, 'licking_seconds', None)
            if lick_npy and lick_npy.exists():
                try:
                    event_times = _np_load(lick_npy)
                    logger.info(f"Loaded {len(event_times)} licking events directly from {lick_npy}")
                except Exception as e:
                    logger.warning(f"Failed to load licking_seconds.npy: {e}")
                    
            if event_times is None:
                # Fallback to licking CSV
                event_file = getattr(paths, 'event_licking', None)
                if event_file and event_file.exists():
                    try:
                        event_df = self.load(event_path=event_file, sync_to_dlc=False)
                        event_df = self.detect_onsets(event_df)
                    except Exception as e:
                        logger.error(f"Failed to load licking CSV {event_file}: {e}")

        elif 'reward' in event_type_name:
            event_file = getattr(paths, 'event_corner', getattr(paths, 'event_reward', None))
            if event_file and getattr(event_file, 'exists', lambda: False)():
                try:
                    event_df = self.load(event_path=event_file, sync_to_dlc=False)
                except Exception as e:
                    logger.error(f"Failed to load event file {event_file}: {e}")
                    return np.array([])
                
                if 'Water' not in event_df.columns:
                    logger.error("Water column not found in event file.")
                    return np.array([])
                
                # Directly find when Water turns from False to True (onset)
                event_df = self.detect_onsets(event_df, target_column='Water')
                
                if event_type_name in ['reward_first', 'reward_second']:
                    port_series = self.infer_port_id(event_df)
                    current_ports = port_series.reindex(event_df.index).fillna(0).values
                    
                    is_first = np.zeros(len(current_ports), dtype=bool)
                    is_second = np.zeros(len(current_ports), dtype=bool)
                        
                    if len(current_ports) > 0:
                        is_first[0] = True
                        prev_port = current_ports[0]
                            
                        for i in range(1, len(current_ports)):
                            curr_port = current_ports[i]
                            if curr_port != 0 and prev_port != 0:
                                if curr_port == prev_port:
                                    is_second[i] = True
                                else:
                                    is_first[i] = True
                            else:
                                is_first[i] = True
                                
                            if curr_port != 0:
                                prev_port = curr_port
                                    
                    if event_type_name == 'reward_first':
                        event_df = event_df[is_first]
                        logger.info(f"Filtered for First Reward (Switch): {len(event_df)} events")
                    elif event_type_name == 'reward_second':
                        event_df = event_df[is_second]
                        logger.info(f"Filtered for Second Reward (Repeat): {len(event_df)} events")

        # Extract event times from event_df if they haven't been loaded yet (like from npy)
        if event_times is None and event_df is not None:
            strobe_path = None
            
            # Prefer using paths object which has already resolved Kilosort dir
            if paths and getattr(paths, 'strobe_seconds', None) and paths.strobe_seconds.exists():
                strobe_path = paths.strobe_seconds
            elif paths and getattr(paths, 'kilosort_dir', None) and (paths.kilosort_dir / "strobe_seconds.npy").exists():
                strobe_path = paths.kilosort_dir / "strobe_seconds.npy"
            elif hasattr(self, 'base_path') and self.base_path:
                 potential_strobe = self.base_path / "kilosort4" / "sorter_output" / "strobe_seconds.npy"
                 if potential_strobe.exists():
                     strobe_path = potential_strobe
                 elif (self.base_path / "strobe_seconds.npy").exists():
                     strobe_path = self.base_path / "strobe_seconds.npy"
                 else:
                     # Check if it's nested in a probe directory
                     probe_dirs = list(self.base_path.rglob("*_imec*"))
                     if probe_dirs:
                         potential_strobe_nested = probe_dirs[0] / "kilosort4" / "sorter_output" / "strobe_seconds.npy"
                         if potential_strobe_nested.exists():
                             strobe_path = potential_strobe_nested
                     
            event_times = self.get_event_times(event_df, strobe_path=strobe_path)

        if event_times is None:
            return np.array([])
            
        # Ensure times are sorted for correct filtering/PETH
        if len(event_times) > 0:
            event_times.sort()

        # 6. Post-Time Filtering (Lick Bouts)
        if event_type_name == 'licking_bout_start':
            bout_threshold = 0.5
            
            if len(event_times) > 1:
                inter_lick_intervals = np.diff(event_times)
                bout_start_indices = np.where(inter_lick_intervals > bout_threshold)[0] + 1
                bout_start_indices = np.insert(bout_start_indices, 0, 0)
                
                event_times = event_times[bout_start_indices]
                total_raw = len(event_df) if event_df is not None else "N/A"
                logger.info(f"Filtered {total_raw} raw licks to {len(event_times)} lick bout starts (ISI > {bout_threshold}s)")
            else:
                logger.info("Not enough licks to determine bouts.")

        return event_times

class PhotometryDataLoader(DataStreamLoader):
    """
    Load TDT photometry on the NIDQ (spike / video) clock.

    Three things are handled here that the previous loader got wrong:

    1. Sampling rate. ``quickdemod`` decimates the raw 6103.5 Hz stream by an integer factor
       (round(fs/300) = 20), so the true rate is 305.176 Hz. Older ``*_offdemod.mat`` /
       ``*_dFF.mat`` files store the nominal 300 Hz. The true rate is recovered from the
       recording duration stored in the offdemod file.
    2. Clock. TDT and SpikeGLX are started by hand a few seconds apart. The camera strobe is
       recorded by both systems (TDT epoc ``Tr_<box>``; NIDQ digital line 0 ->
       ``strobe_seconds.npy``), so TDT time is mapped onto NIDQ time pulse by pulse.
    3. Bandwidth. ``*_dFF.mat`` is low-passed at 1 Hz and high-passed with a 10 s window.
       With ``dff_source='offdemod'`` dF/F is recomputed from the demodulated 465/405 traces
       (10 Hz bandwidth) with a gentle low-pass and a slow detrend only.
    """

    # Standard TDT RZ processor sample clocks
    _TDT_RAW_RATES = [24414.0625 * 2.0 ** k for k in range(-5, 3)]

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _find_offdemod(dff_path: Optional[Path], raw_path: Optional[Path]) -> Optional[Path]:
        if raw_path is not None and Path(raw_path).exists():
            return Path(raw_path)
        if dff_path is not None:
            cands = [q for q in Path(dff_path).parent.glob("*UnivRAW_offdemod.mat")
                     if not q.name.startswith("._")]
            if cands:
                return cands[0]
        return None

    @staticmethod
    def _infer_strobe_path(tdt_file: Path) -> Optional[Path]:
        """<mouse>/TDT/<yymmdd>/<file>  ->  <mouse>/<mouse>_<mmddyyyy>_g*/..._imec0/kilosort4/sorter_output/strobe_seconds.npy"""
        try:
            tdt_file = Path(tdt_file)
            yymmdd = tdt_file.parent.name
            if not (len(yymmdd) == 6 and yymmdd.isdigit()):
                import re
                m = re.search(r"-(\d{6})-", tdt_file.name)
                yymmdd = m.group(1)
            mmddyyyy = f"{yymmdd[2:4]}{yymmdd[4:6]}20{yymmdd[0:2]}"
            mouse_dir = tdt_file.parent.parent.parent
            hits = sorted(mouse_dir.glob(f"*_{mmddyyyy}_g*/*_imec0/kilosort4/sorter_output/strobe_seconds.npy"))
            hits = [q for q in hits if not q.name.startswith("._")]
            return hits[0] if hits else None
        except Exception:
            return None

    @classmethod
    def _snap_fs(cls, fs_est: float, nominal: float = 300.0) -> float:
        best = None
        for raw in cls._TDT_RAW_RATES:
            k = round(raw / nominal)
            if k < 1:
                continue
            c = raw / k
            if best is None or abs(c - fs_est) < abs(best - fs_est):
                best = c
        if best is not None and abs(best - fs_est) / fs_est < 5e-4:
            return float(best)
        return float(fs_est)

    def _read_offdemod(self, off_path: Path, box: Optional[int], channel: Optional[str] = 'auto') -> Dict[str, Any]:
        """Return true Fs, the strobe epoc (TDT clock) and the 465/405 demodulated traces for the box."""
        out: Dict[str, Any] = {}
        with h5py.File(off_path, 'r') as f:
            h = f['handles']
            saved_fs = float(np.array(h['Fs']).squeeze())
            # which box carries the camera strobe?
            counts = {}
            for b in range(1, 5):
                key = f'Tr_{b}_on'
                if key in h and h[key].dtype.kind == 'f':
                    counts[b] = int(np.prod(h[key].shape))
            if box is None:
                box = max(counts, key=counts.get) if counts else 1
            out['box'] = box
            out['tdt_strobe'] = (np.array(h[f'Tr_{box}_on']).ravel().astype(np.float64)
                                 if box in counts else np.array([]))
            # Which fluorophore was recorded? Cohorts differ: green sensor on 465_1 (control 405_1)
            # or red sensor on 560_2 (control 405_2). An unused channel sits at ~0.001 V noise.
            options = {'465': (f'Fi{box}rOffDmd465_1', f'Fi{box}rOffDmd405_1', 0),
                       '560': (f'Fi{box}rOffDmd560_2', f'Fi{box}rOffDmd405_2', 2)}
            if channel in (None, 'auto'):
                levels = {}
                for name, (sk, _, _) in options.items():
                    if sk in h:
                        x = h[sk][0, ::50] if h[sk].ndim == 2 else np.array(h[sk]).ravel()[::50]
                        levels[name] = float(np.nanmedian(x))
                channel = max(levels, key=levels.get)
                if levels[channel] < 0.01:
                    logger.warning(f"All photometry channels look empty in {off_path.name}: {levels}")
                logger.info(f"Photometry channel auto-selected: {channel} (median levels {levels})")
            sig_key, ctl_key, pair_index = options[str(channel)]
            out['channel'], out['pair_index'] = str(channel), pair_index
            n = int(h[sig_key].shape[-1])
            out['n'] = n
            out['sig'] = np.array(h[sig_key]).ravel().astype(np.float64)
            out['ctl'] = np.array(h[ctl_key]).ravel().astype(np.float64)
            fs_true = saved_fs
            if 'whole_session_sampleNs' in f and 'orig_Fs' in f:
                dur = float(np.array(f['whole_session_sampleNs']).squeeze()) / float(np.array(f['orig_Fs']).squeeze())
                fs_est = n / dur
                if abs(saved_fs - fs_est) / fs_est > 2e-3:       # saved value is the nominal rate
                    fs_true = self._snap_fs(fs_est, nominal=saved_fs)
                    logger.info(f"TDT Fs: file says {saved_fs:.3f} Hz, duration implies {fs_est:.3f} Hz "
                                f"-> using {fs_true:.6f} Hz")
            out['fs'] = fs_true
        return out

    @staticmethod
    def _read_dff_mat(dff_path: Path, box_index: int = 0, pair_index: int = 0) -> Tuple[np.ndarray, float]:
        dff_vals, fs = None, None
        try:
            with h5py.File(dff_path, 'r') as f:
                pair_refs = np.ravel(f['dFF']['pair'])
                pair_grp = f[pair_refs[min(pair_index, len(pair_refs) - 1)]]
                dff_vals = np.array(pair_grp['data']).squeeze().astype(np.float64)
                fs = float(np.array(pair_grp['Fs']).squeeze())
        except Exception:
            pass
        if dff_vals is None:
            dff_struct = sio.loadmat(dff_path)
            obj = dff_struct.get('dFF', None)
            if obj is None:
                obj = dff_struct.get('dFFOut', None)
            if obj is None:
                standard_keys = {'__header__', '__version__', '__globals__'}
                var_name = next((k for k in dff_struct if k not in standard_keys), None)
                obj = dff_struct[var_name] if var_name else None
            val = obj[0, 0]
            names = set(val.dtype.names)
            if 'pair' in names:
                pa = val['pair']
                pair0 = pa[0, min(pair_index, pa.shape[1] - 1)]
            elif 'box' in names:
                box_arr = val['box']
                bi = min(box_index, box_arr.shape[1] - 1)
                pa = box_arr[0, bi]['pair']
                pair0 = pa[0, min(pair_index, pa.shape[1] - 1)]
            else:
                raise ValueError(f"Unrecognised dFF struct in {dff_path}")
            dff_vals = np.array(pair0['data']).squeeze().astype(np.float64)
            fs = float(np.array(pair0['Fs']).squeeze())
        return np.atleast_1d(dff_vals).ravel(), fs

    @staticmethod
    def compute_dff(sig: np.ndarray, ctl: np.ndarray, fs: float,
                    lowpass_hz: Optional[float] = 5.0, detrend_sec: Optional[float] = 120.0,
                    fit_control: bool = True) -> np.ndarray:
        """Isosbestic-corrected dF/F.

        1. light low-pass of both channels,
        2. each channel is turned into its own dF/F0 with a slow moving-average baseline F0
           (removes bleaching separately in each channel),
        3. the 405 -> signal slope is fitted on these DETRENDED traces and b * dF/F(405) is subtracted.

        The previous version (and pMAT's DeltaF) fitted 405 -> signal on the raw whole-session traces. That fit
        is dominated by the shared slow bleaching decay, so its slope is far too large for fast fluctuations:
        it over-subtracted 405 and left the "corrected" trace anti-correlated with 405 (r down to -0.9).
        With fit_control=False only steps 1-2 are applied (used for the control trace itself).
        """
        from scipy.signal import butter, sosfiltfilt, fftconvolve
        sig = pd.Series(sig).interpolate(limit_direction='both').values.astype(np.float64)
        ctl = pd.Series(ctl).interpolate(limit_direction='both').values.astype(np.float64)
        if lowpass_hz and lowpass_hz < fs / 2:
            sos = butter(2, lowpass_hz / (fs / 2), output='sos')
            sig, ctl = sosfiltfilt(sos, sig), sosfiltfilt(sos, ctl)

        def _dff0(x):
            w = int((detrend_sec or 120.0) * fs) | 1
            if w >= len(x):
                f0 = np.full_like(x, np.median(x))
            else:
                win = np.hanning(w)
                f0 = fftconvolve(x, win, mode='same') / fftconvolve(np.ones_like(x), win, mode='same')
            f0 = np.where(np.abs(f0) < 1e-9, np.median(x), f0)
            return (x - f0) / f0

        d_sig = _dff0(sig)
        if not fit_control:
            return d_sig
        d_ctl = _dff0(ctl)
        e = int(5 * fs)                                   # ignore LED settling / filter edges when fitting
        sl = slice(e, len(sig) - e) if len(sig) > 4 * e else slice(None)
        x, y = d_ctl[sl], d_sig[sl]
        # plain least squares on ALL samples: the large shared excursions (cable knocks, movement) are exactly what
        # the control has to remove, so they must not be trimmed from the fit
        keep = np.ones(len(x), bool)
        slope = float(np.dot(x[keep] - x[keep].mean(), y[keep] - y[keep].mean()) /
                      (np.dot(x[keep] - x[keep].mean(), x[keep] - x[keep].mean()) + 1e-20))
        if slope < 0:
            logger.warning(f"405 -> signal slope is negative ({slope:.3f}) on the fast timescale; no 405 subtraction applied")
            slope = 0.0
        PhotometryDataLoader._last_fit_slope = slope
        return d_sig - slope * d_ctl

    # --------------------------------------------------------------------- load
    def load(
        self,
        dff_path: Optional[Path],
        raw_path: Optional[Path] = None,
        strobe_path: Optional[Path] = None,
        dff_source: str = 'auto',
        lowpass_hz: Optional[float] = 5.0,
        detrend_sec: Optional[float] = 120.0,
        box: Optional[int] = None,
        channel: Optional[str] = 'auto',
        require_sync: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            dff_path: ``*_dFF.mat`` (stage 2). May be None if raw_path is given.
            raw_path: ``*_UnivRAW_offdemod.mat`` (stage 1). Looked up next to dff_path if omitted.
            strobe_path: NIDQ ``strobe_seconds.npy``. Inferred from the folder layout if omitted.
            dff_source: 'offdemod' = recompute dF/F from stage 1 (recommended),
                        'mat' = use the 0.1-1 Hz band-limited stage-2 values,
                        'auto' = 'offdemod' when stage 1 is available, else 'mat'.
            channel: 'auto' (pick the channel that carries signal), '465' (green sensor, 405_1 control)
                     or '560' (red sensor on sensor 2, 405_2 control).
            require_sync: raise instead of warning when the strobe alignment is impossible.

        Returns dict with
            dff_values, dff_timestamps (seconds on the NIDQ / spike clock),
            dff_timestamps_tdt (TDT clock), fs, sync (dict describing the alignment).
        """
        dff_path = Path(dff_path) if dff_path else None
        if dff_path is not None and not dff_path.exists():
            raise FileNotFoundError(f"dFF file not found: {dff_path}")
        off_path = self._find_offdemod(dff_path, raw_path)
        if dff_path is None and off_path is None:
            raise FileNotFoundError("No photometry file given")

        off = None
        if off_path is not None:
            try:
                off = self._read_offdemod(off_path, box, channel)
            except Exception as e:
                logger.warning(f"Could not read {off_path.name}: {e}")

        use_off = (dff_source == 'offdemod') or (dff_source == 'auto' and off is not None)
        if use_off:
            if off is None:
                raise FileNotFoundError("dff_source='offdemod' requested but stage-1 file is unavailable")
            fs = off['fs']
            dff_vals = self.compute_dff(off['sig'], off['ctl'], fs, lowpass_hz, detrend_sec)
            # Control traces processed exactly like the signal but WITHOUT isosbestic correction.
            # Anything the 405 trace shares with behaviour / spikes is movement or haemodynamic artefact,
            # so running an analysis on 'control_values' gives its artefact floor.
            _flat = np.ones_like(off['ctl'])
            ctl_vals = self.compute_dff(off['ctl'], _flat, fs, lowpass_hz, detrend_sec, fit_control=False)
            sig_raw_vals = self.compute_dff(off['sig'], _flat, fs, lowpass_hz, detrend_sec, fit_control=False)
            source = 'offdemod'
        else:
            dff_vals, fs_saved = self._read_dff_mat(
                dff_path, box_index=(off['box'] - 1) if off else 0,
                pair_index=off['pair_index'] if off else (2 if str(channel) == '560' else 0))
            fs = off['fs'] if off is not None else fs_saved
            if off is None:
                logger.warning("Stage-1 file not found: cannot verify the photometry sampling rate "
                               f"(using stored {fs_saved} Hz, which is nominal in older files).")
            source = 'mat'

        if not use_off:
            ctl_vals = sig_raw_vals = None
        else:
            # LED switch-on / filter-edge transients reach several hundred % in the first seconds: blank them
            _e = int(5 * fs)
            for _arr in (dff_vals, ctl_vals, sig_raw_vals):
                if _arr is not None and len(_arr) > 4 * _e:
                    _arr[:_e] = 0.0
                    _arr[-_e:] = 0.0
        t_tdt = np.arange(len(dff_vals)) / fs

        # ---- map TDT clock -> NIDQ clock with the shared camera strobe
        sync = {'method': 'none', 'fs': fs, 'source': source,
                'channel': off['channel'] if off else str(channel)}
        ts = t_tdt
        if strobe_path is None:
            strobe_path = self._infer_strobe_path(off_path or dff_path)
        ni = None
        if strobe_path is not None and Path(strobe_path).exists():
            ni = _np_load(strobe_path).ravel().astype(np.float64)
        td = off['tdt_strobe'] if off is not None else np.array([])
        problem = None
        if ni is None:
            problem = "NIDQ strobe_seconds.npy not found"
        elif len(td) == 0:
            problem = "no camera-strobe epoc (Tr_<box>) in the TDT file"
        elif len(td) != len(ni) or len(td) < 10:
            problem = f"strobe count mismatch (TDT {len(td)} vs NIDQ {len(ni)})"
        if problem is None:
            slope, icpt = np.polyfit(td, ni, 1)
            resid = ni - (slope * td + icpt)
            if np.std(resid) > 2e-3:
                problem = f"strobe trains do not line up (residual SD {np.std(resid)*1e3:.2f} ms)"
            else:
                ts = np.interp(t_tdt, td, ni)
                outside = (t_tdt < td[0]) | (t_tdt > td[-1])
                ts[outside] = slope * t_tdt[outside] + icpt      # np.interp clamps; extrapolate linearly
                sync.update(method='strobe', offset_s=float(ni[0] - td[0]), slope=float(slope),
                            intercept=float(icpt), resid_ms=float(np.std(resid) * 1e3),
                            n_pulses=int(len(td)), strobe_path=str(strobe_path))
                logger.info(f"Photometry synced to NIDQ clock: offset {sync['offset_s']:.3f} s, "
                            f"drift {(slope-1)*1e6:.2f} ppm, residual {sync['resid_ms']:.3f} ms")
        if problem is not None:
            msg = (f"Photometry NOT aligned to the spike clock: {problem}. "
                   f"Timestamps are on the TDT clock (unknown offset of several seconds).")
            if require_sync:
                raise RuntimeError(msg)
            logger.error(msg)
            warnings.warn(msg, RuntimeWarning)
            sync['problem'] = problem

        logger.info(f"Loaded photometry ({source}): {len(dff_vals)} samples @ {fs:.4f} Hz, "
                    f"{ts[0]:.2f} - {ts[-1]:.2f} s")
        return {
            'dff_values': dff_vals,
            'control_values': ctl_vals,          # 405 nm, no correction (None for dff_source='mat')
            'signal_uncorrected_values': sig_raw_vals,
            'isosbestic_fit_slope': getattr(PhotometryDataLoader, '_last_fit_slope', None) if use_off else None,
            'dff_timestamps': ts,
            'dff_timestamps_tdt': t_tdt,
            'fs': fs,
            'channel': sync['channel'],
            'sync': sync,
        }


def derive_da_state(dff: np.ndarray, t: np.ndarray, fs: float,
                    level_smooth_s: float = 0.5, slope_smooth_s: float = 1.0,
                    transient_z: float = 2.0, transient_min_gap_s: float = 1.0) -> Dict[str, np.ndarray]:
    """Derived dopamine state variables for encoding models (Phase 0 of the analysis brief).

    level     robust z-score of dF/F smoothed with a Gaussian of SD level_smooth_s
    slope     time derivative (z per second) of dF/F smoothed with SD slope_smooth_s
    rising    slope > +0.5 z/s  (boolean);  falling: slope < -0.5 z/s
    transient_onset / transient_peak   sample indices of transients: peaks of the level trace above
              transient_z with prominence >= 1, at least transient_min_gap_s apart; onset = last crossing of
              level 0.5 before the peak
    All arrays are aligned with `t`. Level and slope are deliberately separate regressors: the sensor is
    slow and spatially averaged, so the sign of the slope (rising vs falling) is the time-resolved
    information it carries, not spike-to-transient timing.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    x = np.asarray(dff, float)
    med = np.nanmedian(x); mad = 1.4826 * np.nanmedian(np.abs(x - med))
    z = np.clip((x - med) / (mad if mad > 0 else (np.nanstd(x) or 1.0)), -15, 15)
    level = gaussian_filter1d(z, level_smooth_s * fs)
    slope = np.gradient(gaussian_filter1d(z, slope_smooth_s * fs)) * fs
    pk, _ = find_peaks(level, height=transient_z, prominence=1.0, distance=int(transient_min_gap_s * fs))
    onset = []
    for p in pk:
        below = np.where(level[:p] < 0.5)[0]
        onset.append(int(below[-1]) if len(below) else 0)
    return dict(level=level, slope=slope, rising=slope > 0.5, falling=slope < -0.5,
                transient_peak=pk.astype(int), transient_onset=np.asarray(onset, int), t=np.asarray(t))


class StrobeDataLoader(DataStreamLoader):
    """Load strobe_seconds.npy for time synchronization."""
    
    def load(self, strobe_path: Path) -> np.ndarray:
        """
        Load strobe_seconds.npy.
        
        Args:
            strobe_path: Path to strobe_seconds.npy
        
        Returns:
            Array of strobe times in seconds
        """
        if not strobe_path or not strobe_path.exists():
            raise FileNotFoundError(f"Strobe file not found: {strobe_path}")
        
        strobe_seconds = _np_load(strobe_path)
        strobe_seconds = strobe_seconds.flatten()
        
        logger.info(f"Loaded {len(strobe_seconds)} strobe timestamps")
        return strobe_seconds

class VAMEDataLoader(DataStreamLoader):
    """
    Loader for VAME behavioral motif data.
    VAME data is typically structured as:
    vame_dir / results / <session_name> / VAME_Stability / <method>-<n_clusters> / <labels>.npy
    """
    def load(self, vame_dir: Path, method: str = 'kmeans', n_clusters: int = 10,
              date_str: Optional[str] = None) -> Dict[str, Any]:
        """
        Load VAME labels and latent vectors.
        
        Args:
            vame_dir: Path to VAME project directory
            method: 'kmeans' or 'hmm'
            n_clusters: Number of clusters (motifs)
            date_str: Optional ISO date string (YYYY-MM-DD) used to pick the
                      matching session directory when results contains multiple
                      per-day subdirectories (e.g. multi-session VAME).
            
        Returns:
            Dict containing labels, latent_vectors, and metadata
        """
        if not vame_dir or not vame_dir.exists():
            raise FileNotFoundError(f"VAME directory not found: {vame_dir}")
            
        results_dir = vame_dir / "results"
        if not results_dir.exists():
            raise FileNotFoundError(f"VAME results directory not found: {results_dir}")
            
        # 1. Auto-discover session name; prefer the directory matching date_str
        session_dirs = [d for d in results_dir.iterdir() if d.is_dir()]
        if not session_dirs:
            raise FileNotFoundError(f"No session results found in {results_dir}")
        
        session_dir = None
        # Try to match by date string (YYYY-MM-DD or compact variants)
        if date_str:
            # Normalise to YYYY-MM-DD so we can match ISO date fragments in folder names
            try:
                from datetime import datetime
                for fmt in ("%Y-%m-%d", "%m%d%Y", "%y%m%d", "%Y%m%d"):
                    try:
                        dt = datetime.strptime(date_str, fmt)
                        iso = dt.strftime("%Y-%m-%d")
                        break
                    except ValueError:
                        continue
                else:
                    iso = date_str  # fallback: use as-is
                for sd in session_dirs:
                    if iso in sd.name:
                        session_dir = sd
                        break
            except Exception:
                pass
        if session_dir is None:
            session_dir = session_dirs[0]  # fallback: first directory
        session_name = session_dir.name
        
        stability_dir = session_dir / "VAME_Stability"
        method_dir = stability_dir / f"{method}-{n_clusters}"
        
        if not method_dir.exists():
            raise FileNotFoundError(f"VAME method directory not found: {method_dir}")
            
        # 2. Load Labels
        label_pattern = f"{n_clusters}_{method}_label_{session_name}.npy"
        label_path = method_dir / label_pattern
        
        if not label_path.exists():
            # Try a fuzzy match if exact name fails
            found = list(method_dir.glob(f"*{method}_label*.npy"))
            if found:
                label_path = found[0]
            else:
                raise FileNotFoundError(f"VAME labels not found in {method_dir}")
                
        labels = _np_load(label_path)
        
        # 3. Load Latent Vectors
        latent_path = stability_dir / "latent_vectors.npy"
        latent_vectors = None
        if latent_path.exists():
            latent_vectors = _np_load(latent_path)
            
        # 4. Load Motif Usage and Cluster Centers (if kmeans)
        motif_usage = None
        usage_path = method_dir / f"motif_usage_{session_name}.npy"
        if usage_path.exists():
            motif_usage = _np_load(usage_path)
            
        cluster_centers = None
        if method == 'kmeans':
            centers_path = method_dir / f"cluster_center_{session_name}.npy"
            if centers_path.exists():
                cluster_centers = _np_load(centers_path)
        
        logger.info(f"Loaded VAME {method} labels for session {session_name}: {len(labels)} frames")
        
        return {
            'labels': labels,
            'latent_vectors': latent_vectors,
            'motif_usage': motif_usage,
            'cluster_centers': cluster_centers,
            'n_clusters': n_clusters,
            'method': method,
            'session_name': session_name
        }

class LFPDataLoader(DataStreamLoader):
    """
    Load LFP data using SpikeInterface with TPrime synchronization.
    Supports CSD and Bipolar referencing.
    """
    

    def __init__(self, lfp_dir: Path, kilosort_dir: Path):
        """
        Initialize LFP Loader.
        
        Args:
            lfp_dir: Path to LFP directory (containing binary.json or similar)
            kilosort_dir: Path to Kilosort output (for sync)
        """
        self.lfp_dir = lfp_dir
        self.kilosort_dir = kilosort_dir
        
        # Initialize defaults
        self.extractor = None
        self.fs = None
        self.channel_ids = None
        self.sync_params = None
        self.t_start = 0.0
        
        if not lfp_dir or not lfp_dir.exists():
            logger.warning(f"LFP folder not found: {lfp_dir}. LFP loading will fail.")
            self.extractor = None
            return

        # Load Extractor
        try:
            # We assume it's a binary recording saved by spikeinterface
            if si is None:
                raise ImportError("spikeinterface is required for LFP loading")
            self.extractor = si.load_extractor(lfp_dir)
            
            # Ensure loaded is a BaseRecording
            if not isinstance(self.extractor, si.BaseRecording):
                 raise TypeError("Loaded object is not a RecordingExtractor")
                 
        except Exception as e:
            logger.error(f"Failed to load LFP extractor from {lfp_dir}: {e}")
            self.extractor = None
            return
            
        self.fs = self.extractor.get_sampling_frequency()
        self.channel_ids = self.extractor.get_channel_ids()
        self._compute_sync_params()

    def _compute_sync_params(self):
        """
        Compute linear transform from LFP Sample Space -> TPrime Adjusted Time.
        """
        if not self.kilosort_dir or not self.kilosort_dir.exists():
            logger.warning("Kilosort directory missing. Cannot sync LFP.")
            return

        st_path = self.kilosort_dir / "spike_times.npy"
        sa_path = self.kilosort_dir / "spike_seconds_adj.npy"
        
        if not st_path.exists() or not sa_path.exists():
             logger.warning("Spike timing files do not exist in kilosort_dir.")
             return
             
        # Load sample
        spike_samples = _np_load(st_path).flatten()
        spike_adj = _np_load(sa_path).flatten()
        
        # Use a subset for fitting to save memory/time
        n_points = 50000
        if len(spike_samples) > n_points:
            indices = np.linspace(0, len(spike_samples)-1, n_points, dtype=int)
            x = spike_samples[indices].flatten()
            y = spike_adj[indices].flatten()
        else:
            x = spike_samples.flatten()
            y = spike_adj.flatten()
            
        # Fit: Adjusted_Time = m * Spike_Sample + c
        A = np.vstack([x, np.ones(len(x))]).T
        m, c = np.linalg.lstsq(A, y, rcond=None)[0]
        
        # The LFP was resampled in software from the AP stream, so LFP sample i corresponds to
        # AP sample i * (imSampRate / lfp_fs). imSampRate is the calibrated rate (e.g. 29999.709),
        # so the ratio is NOT exactly 30; assuming 30 drifts ~10 ppm (~17 ms per 30 min).
        ratio = 30.0
        try:
            imec_dir = self.kilosort_dir.parent.parent
            metas = [q for q in imec_dir.glob("*.ap.meta") if not q.name.startswith("._")]
            metas.sort(key=lambda q: ("tcat" not in q.name, q.name))
            for line in metas[0].read_text(errors="ignore").splitlines():
                if line.startswith("imSampRate="):
                    ratio = float(line.split("=", 1)[1]) / float(self.fs)
                    break
        except Exception as e:
            logger.warning(f"Could not read imSampRate for LFP sync ({e}); assuming 30:1 ratio")
        self.sync_params = {'m': m, 'c': c, 'ratio': ratio}
        logger.info(f"LFP Sync: fit m={m:.9f}, c={c:.4f} using spike times (AP:LFP ratio {ratio:.6f})")

    def get_data(
        self, 
        start_time: float, 
        end_time: float, 
        channels: Optional[List[int]] = None, 
        reference: str = 'csd'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get LFP traces and timestamps aligned to TPrime.
        
        Args:
            start_time, end_time: Time window in Adjusted Seconds
            channels: List of channel indices to load (if None, load all)
            reference: 'none', 'car' (common average), 'bipolar', 'csd'
            
        Returns:
            traces: (N_samples, N_channels)
            timestamps: (N_samples,) aligned to TPrime
        """
        if self.extractor is None:
            raise RuntimeError("LFP Extractor not initialized")
        if self.sync_params:
            m = self.sync_params['m']
            c = self.sync_params['c']
            r = self.sync_params['ratio']
            
            s_sample = int((start_time - c) / (m * r))
            e_sample = int((end_time - c) / (m * r))
        else:
            s_sample = int(start_time * self.fs)
            e_sample = int(end_time * self.fs)
            
        n_samples = self.extractor.get_num_samples()
        s_sample = max(0, s_sample)
        e_sample = min(n_samples, e_sample)
        
        if s_sample >= e_sample:
            return np.array([]), np.array([])
            
        if reference == 'car':
            rec = spre.common_reference(self.extractor, reference='global', operator='average')
            traces = rec.get_traces(
                start_frame=s_sample, 
                end_frame=e_sample, 
                channel_ids=channels,
                return_scaled=True
            )
        elif reference in ['bipolar', 'csd']:
             all_traces = self.extractor.get_traces(
                start_frame=s_sample, 
                end_frame=e_sample, 
                channel_ids=None, # Load all
                return_scaled=True
            )
             
             locs = self.extractor.get_channel_locations() # (N, 2)
             keys = self.extractor.get_property_keys()
             
             if 'group' in keys:
                 groups = self.extractor.get_property('group')
             else:
                 groups = np.zeros(self.extractor.get_num_channels(), dtype=int)
                 
             sort_idx = np.lexsort((locs[:, 1], locs[:, 0], groups))
             
             sorted_traces = all_traces[:, sort_idx]
             sorted_groups = groups[sort_idx]
             sorted_x = locs[sort_idx, 0]
             
             if reference == 'bipolar':
                 next_traces = np.roll(sorted_traces, -1, axis=1)
                 next_groups = np.roll(sorted_groups, -1)
                 next_x = np.roll(sorted_x, -1)
                 
                 valid_mask = (sorted_groups == next_groups) & (sorted_x == next_x)
                 valid_mask[-1] = False 
                 
                 ref_traces = sorted_traces.copy()
                 ref_traces[:, valid_mask] -= next_traces[:, valid_mask]
                 
                 ref_traces[:, ~valid_mask] = 0

             elif reference == 'csd':
                 g = sorted_groups
                 x = sorted_x
                 
                 valid_groups = (g[:-2] == g[1:-1]) & (g[1:-1] == g[2:])
                 valid_x = (x[:-2] == x[1:-1]) & (x[1:-1] == x[2:])
                 valid_triads = valid_groups & valid_x
                 
                 valid_mask = np.zeros(len(g), dtype=bool)
                 valid_mask[1:-1] = valid_triads
                 
                 csd_full = convolve1d(sorted_traces, [-1, 2, -1], axis=1, mode='constant', cval=0.0)
                 
                 ref_traces = np.zeros_like(sorted_traces)
                 ref_traces[:, valid_mask] = csd_full[:, valid_mask]
                 
             output_all = np.zeros_like(ref_traces)
             output_all[:, sort_idx] = ref_traces
             
             if channels is not None:
                 all_ids = self.extractor.get_channel_ids()
                 id_to_idx = {id: i for i, id in enumerate(all_ids)}
                 req_indices = [id_to_idx[ch] for ch in channels if ch in id_to_idx]
                 traces = output_all[:, req_indices]
             else:
                 traces = output_all

        else:
             traces = self.extractor.get_traces(
                start_frame=s_sample, 
                end_frame=e_sample, 
                channel_ids=channels,
                return_scaled=True
            )

        lfp_indices = np.arange(s_sample, e_sample)
        if self.sync_params:
            m = self.sync_params['m']
            c = self.sync_params['c']
            r = self.sync_params['ratio']
            timestamps = m * (lfp_indices * r) + c
        else:
            timestamps = lfp_indices / self.fs
            
        return traces, timestamps

@dataclass
class DataPaths:
    """Container for all data file paths for a session."""
    # Neural data paths
    neural_base: Optional[Path] = None
    kilosort_dir: Optional[Path] = None
    lfp_dir: Optional[Path] = None
    rastermap_dir: Optional[Path] = None
    analyzer_beh: Optional[Path] = None
    analyzer_tag: Optional[Path] = None
    
    # Event files
    event_corner: Optional[Path] = None
    event_licking: Optional[Path] = None
    event_reward: Optional[Path] = None
    event_condition_switch: Optional[Path] = None
    
    # Pre-processed event times
    licking_seconds: Optional[Path] = None
    strobe_seconds: Optional[Path] = None
    
    # DLC data
    dlc_h5: Optional[Path] = None
    
    # Video
    video_avi: Optional[Path] = None
    
    # TDT (dopamine) data
    tdt_dff: Optional[Path] = None
    tdt_raw: Optional[Path] = None
    tdt_sampling_rate: Optional[float] = None
    
    # Metadata
    mouse_id: Optional[str] = None
    date_str: Optional[str] = None
    genotype: Optional[str] = 'Unknown'
    date_mmddyyyy: Optional[str] = None  # MMDDYYYY format
    date_yyyymmdd: Optional[str] = None  # YYYY-MM-DD format
    date_yymmdd: Optional[str] = None    # YYMMDD format (for TDT: last 2 digits of year, month, day)
    base_path: Optional[Path] = None
    neural_base_path: Optional[Path] = None
    vame_dir: Optional[Path] = None


def convert_date_formats(date_str: str) -> Dict[str, str]:
    """
    Convert date string to multiple formats used in the pipeline.
    
    Accepts dates in formats:
    - MMDDYYYY (e.g., "09182025")
    - YYYY-MM-DD (e.g., "2025-09-18")
    - YYMMDD (e.g., "250918") - last 2 digits of year, month, day (for TDT)
    - YYYYMMDD (e.g., "20250918")
    
    Returns dict with keys: 'mmddyyyy', 'yyyymmdd', 'yymmdd', 'date_obj'
    """
    date_obj = None
    mmddyyyy = None
    yyyymmdd = None
    yymmdd = None
    
    # Try to parse the date string
    if len(date_str) == 8 and not date_str.startswith('20'):
        try:
            date_obj = datetime.strptime(date_str, "%m%d%Y")
        except ValueError:
            pass
    elif len(date_str) == 8 and date_str.startswith('20'):
        try:
            date_obj = datetime.strptime(date_str, "%Y%m%d")
        except ValueError:
            pass
    elif len(date_str) == 6:
        # Could be YYMMDD (for TDT) - try this first as it's more common
        try:
            date_obj = datetime.strptime(date_str, "%y%m%d")
        except ValueError:
            # Try DDMMYY as fallback (though less likely)
            try:
                date_obj = datetime.strptime(date_str, "%d%m%y")
            except ValueError:
                pass
    elif '-' in date_str:
        # Likely YYYY-MM-DD
        try:
            date_obj = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            pass
    
    if date_obj is None:
        raise ValueError(f"Could not parse date string: {date_str}")
    
    # Convert to all formats
    mmddyyyy = date_obj.strftime("%m%d%Y")
    yyyymmdd = date_obj.strftime("%Y-%m-%d")
    yyyymmdd_nodash = date_obj.strftime("%Y%m%d")
    yymmdd = date_obj.strftime("%y%m%d")  # YYMMDD format for TDT
    
    return {
        'mmddyyyy': mmddyyyy,
        'yyyymmdd': yyyymmdd,
        'yyyymmdd_nodash': yyyymmdd_nodash,
        'yymmdd': yymmdd,
        'date_obj': date_obj
    }


def validate_data_paths(paths: DataPaths, required: List[str] = None) -> Dict[str, bool]:
    """
    Validate that required data files exist.
    """
    if required is None:
        required = ['neural', 'events']
    
    validation = {}
    
    if 'neural' in required:
        validation['neural'] = (
            paths.kilosort_dir is not None and 
            paths.kilosort_dir.exists() and
            (paths.kilosort_dir / "spike_times.npy").exists()
        )
    
    if 'events' in required:
        validation['events'] = (
            paths.event_corner is not None and
            paths.event_corner.exists() and
            paths.event_licking is not None and
            paths.event_licking.exists()
        )
    
    if 'dlc' in required:
        validation['dlc'] = (
            paths.dlc_h5 is not None and
            paths.dlc_h5.exists()
        )
    
    if 'video' in required:
        validation['video'] = (
            paths.video_avi is not None and
            paths.video_avi.exists()
        )
    
    if 'tdt' in required:
        validation['tdt'] = (
            paths.tdt_dff is not None and
            paths.tdt_dff.exists()
        )
    
    return validation


def print_data_summary(paths: DataPaths):
    """Print a summary of found data files."""
    print(f"\n{'='*60}")
    print(f"Data Summary for Mouse {paths.mouse_id}, Day {paths.date_str}")
    print(f"{'='*60}")
    
    print(f"\nDate formats:")
    print(f"  MMDDYYYY: {paths.date_mmddyyyy}")
    print(f"  YYYY-MM-DD: {paths.date_yyyymmdd}")
    print(f"  YYMMDD (TDT): {paths.date_yymmdd}")
    
    print(f"\nNeural data:")
    if paths.neural_base:
        print(f"  ✓ Base: {paths.neural_base}")
        print(f"  ✓ Kilosort: {paths.kilosort_dir}" if paths.kilosort_dir and paths.kilosort_dir.exists() else f"  ✗ Kilosort: {paths.kilosort_dir}")
        print(f"  ✓ LFP: {paths.lfp_dir}" if paths.lfp_dir and paths.lfp_dir.exists() else f"  ✗ LFP: {paths.lfp_dir}")
    else:
        print(f"  ✗ Neural data not found")
    
    print(f"\nEvent files:")
    print(f"  {'✓' if paths.event_corner and paths.event_corner.exists() else '✗'} Corner: {paths.event_corner}")
    print(f"  {'✓' if paths.event_licking and paths.event_licking.exists() else '✗'} Licking: {paths.event_licking}")
    
    print(f"\nDLC:")
    print(f"  {'✓' if paths.dlc_h5 and paths.dlc_h5.exists() else '✗'} {paths.dlc_h5}")
    
    print(f"\nVideo:")
    print(f"  {'✓' if paths.video_avi and paths.video_avi.exists() else '✗'} {paths.video_avi}")
    
    print(f"\nTDT (Dopamine):")
    print(f"  {'✓' if paths.tdt_dff and paths.tdt_dff.exists() else '✗'} dFF: {paths.tdt_dff}")
    print(f"  {'✓' if paths.tdt_raw and paths.tdt_raw.exists() else '✗'} RAW: {paths.tdt_raw}")
    
    print(f"\n{'='*60}\n")


def load_session_data(
    mouse_id: str,
    day: str,
    base_path: str = ".",
    neural_base_path: Optional[str] = None,
    genotype: Optional[str] = None,
) -> DataPaths:
    """Main function to find and load all data files for a session."""
    base_path = Path(base_path)
    if neural_base_path is None:
        neural_base_path = base_path
    else:
        neural_base_path = Path(neural_base_path)
    
    # 1. Convert Dates
    date_formats = convert_date_formats(day)
    
    # 2. Init DataPaths
    paths = DataPaths(
        mouse_id=mouse_id,
        date_str=day,
        date_mmddyyyy=date_formats['mmddyyyy'],
        date_yyyymmdd=date_formats['yyyymmdd'],
        date_yymmdd=date_formats['yymmdd'],
        base_path=base_path,
        neural_base_path=neural_base_path,
        genotype=genotype if genotype is not None else 'Unknown',
    )
    
    # 3. Locate Neural Data
    session_glob = f"*{mouse_id}_{date_formats['mmddyyyy']}*"
    imec_dir = None
    
    potential_dirs = list(neural_base_path.glob(session_glob))
    for d in potential_dirs:
        if d.is_dir():
             # Check for imec folder inside
             imec_subdirs = list(d.glob("*_imec0"))
             if imec_subdirs:
                 imec_dir = imec_subdirs[0]
                 break
    
    if not imec_dir:
        for d in neural_base_path.glob("*_imec0"):
            if mouse_id in d.name and date_formats['mmddyyyy'] in d.name:
                imec_dir = d
                break
                
    if imec_dir:
        paths.neural_base = imec_dir
        paths.kilosort_dir = imec_dir / "kilosort4" / "sorter_output"
        paths.lfp_dir = imec_dir / "LFP"
        paths.rastermap_dir = imec_dir / "rastermap"
        paths.analyzer_beh = imec_dir / "analyzer_beh"

        lick_npy = paths.kilosort_dir / "licking_seconds.npy"
        if lick_npy.exists():
            paths.licking_seconds = lick_npy
        
        if paths.kilosort_dir:
            strobe_npy = paths.kilosort_dir / "strobe_seconds.npy"
            if strobe_npy.exists():
                paths.strobe_seconds = strobe_npy

    # 4. Locate Behavioral/Other Files using Globbing

    # Event Corner
    try:
         event_dir = base_path / "Event"
         if event_dir.exists():
             f = next(event_dir.glob(f"*{mouse_id}*corner*{date_formats['yyyymmdd']}*.csv"), None)
             if not f:
                 f = next(event_dir.glob(f"*{mouse_id}*corner*{date_formats['mmddyyyy']}*.csv"), None)
             paths.event_corner = f
    except: pass
    
    # Event Licking
    try:
         event_dir = base_path / "Event"
         if event_dir.exists():
             f = next(event_dir.glob(f"*{mouse_id}*licking*{date_formats['yyyymmdd']}*.csv"), None)
             if not f:
                 f = next(event_dir.glob(f"*{mouse_id}*licking*{date_formats['mmddyyyy']}*.csv"), None)
             paths.event_licking = f
             
         if not paths.event_licking and paths.event_corner:
             parent = paths.event_corner.parent
             f = next(parent.glob(f"*{mouse_id}*licking*{date_formats['yyyymmdd']}*.csv"), None)
             paths.event_licking = f
    except: pass

    paths.event_reward = paths.event_corner
    paths.event_condition_switch = paths.event_corner
    
    # DLC
    try:
        dlc_dir = base_path / "DLC"
        if dlc_dir.exists():
            f = next(dlc_dir.glob(f"*{mouse_id}*{date_formats['yyyymmdd']}*DLC*.h5"), None)
            if not f:
                f = next(dlc_dir.glob(f"*{mouse_id}*{date_formats['mmddyyyy']}*DLC*.h5"), None)
            paths.dlc_h5 = f
    except: pass

    # Video
    try:
        video_dir = base_path / "Video"
        if video_dir.exists():
             f = next(video_dir.glob(f"*{mouse_id}*{date_formats['yyyymmdd']}*.avi"), None)
             if not f:
                 f = next(video_dir.glob(f"*{mouse_id}*{date_formats['mmddyyyy']}*.avi"), None)
             paths.video_avi = f
    except: pass
    
    # TDT
    try:
        tdt_base = base_path / "TDT"
        session_tdt_dir = tdt_base / date_formats['yymmdd']
        if not session_tdt_dir.exists():
             found = list(tdt_base.glob(f"*{date_formats['yymmdd']}*"))
             if found:
                 session_tdt_dir = found[0]
        
        if session_tdt_dir.exists():
             paths.tdt_dff = (next(session_tdt_dir.glob(f"*{mouse_id}*dFF*.mat"), None)
                              or next(session_tdt_dir.glob("*dFF*.mat"), None))
             paths.tdt_raw = next(session_tdt_dir.glob(f"*UnivRAW_offdemod.mat"), None)
    except: pass
    
    # VAME
    try:
        vame_dirs = [d for d in base_path.glob("vame*") if d.is_dir()]
        # Prefer folder that contains the mouse_id, then fall back to any vame folder
        for vd in vame_dirs:
            if mouse_id in vd.name:
                paths.vame_dir = vd
                break
        if not paths.vame_dir:
            # rglob for explicitly named vame_inference_{mouse_id}
            named = next(base_path.rglob(f"vame_inference_{mouse_id}"), None)
            if named:
                paths.vame_dir = named
        if not paths.vame_dir and vame_dirs:
            # Accept any vame_inference directory present in the base_path
            paths.vame_dir = vame_dirs[0]
    except Exception:
        pass
    
    return paths
