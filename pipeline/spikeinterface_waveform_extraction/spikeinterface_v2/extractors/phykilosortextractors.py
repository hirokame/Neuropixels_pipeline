from __future__ import annotations

from typing import Optional
from pathlib import Path

import numpy as np

from spikeinterface_v2.core import BaseSorting, BaseSortingSegment, read_python
from spikeinterface_v2.core.core_tools import define_function_from_class


class BasePhyKilosortSortingExtractor(BaseSorting):
    """Base SortingExtractor for Phy and Kilosort output folder.

    Parameters
    ----------
    folder_path : str or Path
        Path to the output Phy folder (containing the params.py)
    exclude_cluster_groups : list or str, default: None
        Cluster groups to exclude (e.g. "noise" or ["noise", "mua"]).
    keep_good_only : bool, default: True
        Whether to only keep good units.
    remove_empty_units : bool, default: False
        If True, empty units are removed from the sorting extractor.
    load_all_cluster_properties : bool, default: True
        If True, all cluster properties are loaded from the tsv/csv files.
    """

    installation_mesg = (
        "To use the PhySortingExtractor install pandas: \n\n pip install pandas\n\n"  # error message when not installed
    )

    def __init__(
        self,
        folder_path: Path | str,
        exclude_cluster_groups: Optional[list[str] | str] = None,
        exclude_unitTypes: Optional[list[str] | str] = None,
        keep_good_only: bool = False,
        remove_empty_units: bool = False,
        load_all_cluster_properties: bool = True,
    ):
        try:
            import pandas as pd
        except ImportError:
            raise ImportError(self.installation_mesg)

        phy_folder = Path(folder_path)
        father_folder = phy_folder.parent
        qMetrics_folder = father_folder / "kilosort4qMetrics"
        spike_times = np.load(phy_folder / "spike_times.npy").astype(int)

        if (phy_folder / "spike_clusters.npy").is_file():
            spike_clusters = np.load(phy_folder / "spike_clusters.npy")
        else:
            spike_clusters = np.load(phy_folder / "spike_templates.npy")

        # spike_times and spike_clusters can be 2d sometimes --> convert to 1d.
        spike_times = np.atleast_1d(spike_times.squeeze())
        spike_clusters = np.atleast_1d(spike_clusters.squeeze())

        clust_id = np.unique(spike_clusters)
        unique_unit_ids = [int(c) for c in clust_id]
        params = read_python(str(phy_folder / "params.py"))
        sampling_frequency = params["sample_rate"]

        # try to load cluster info
        cluster_info_files = [
            # p for p in phy_folder.iterdir() if p.suffix in [".csv", ".tsv"] and "cluster_info" in p.name
            p for p in phy_folder.iterdir() if p.suffix in [".tsv"] and "cluster_info" in p.name
        ]

        if len(cluster_info_files) == 1:
            # load properties from cluster_info file
            cluster_info_file = cluster_info_files[0]
            if cluster_info_file.suffix == ".tsv":
                delimiter = "\t"
            else:
                delimiter = ","
            cluster_info = pd.read_csv(cluster_info_file, delimiter=delimiter)
        else:
            # # load properties from other tsv/csv files
            # all_property_files = [p for p in phy_folder.iterdir() if p.suffix in [".csv", ".tsv"]]
            # bc_files = [p for p in qMetrics_folder.iterdir() if p.suffix in [".csv", ".tsv"]]
            all_property_files = [p for p in phy_folder.iterdir() if p.suffix in [".tsv"]]
            bc_files = [p for p in qMetrics_folder.iterdir() if p.suffix in [".tsv"]]
            

            cluster_info = None
            for file in all_property_files:
                if file.suffix == ".tsv":
                    delimiter = "\t"
                else:
                    delimiter = ","
                new_property = pd.read_csv(file, delimiter=delimiter)
                if cluster_info is None:
                    cluster_info = new_property
                else:
                    cluster_info = pd.merge(cluster_info, new_property, on="cluster_id", suffixes=[None, "_repeat"])
            
            for file in bc_files:
                if file.suffix == ".tsv":
                    delimiter = "\t"
                else:
                    delimiter = ","
                new_property = pd.read_csv(file, delimiter=delimiter)
                print(file)
                # print datatype
                
                print(new_property.dtypes)
                
                if "cluster_id" not in new_property.columns:
                    new_property["cluster_id"] = cluster_info["cluster_id"]
                    
                if cluster_info is None:
                    cluster_info = new_property
                else:
                    cluster_info = pd.merge(cluster_info, new_property, on="cluster_id", suffixes=[None, "_repeat"])

        # in case no tsv/csv files are found populate cluster info with minimal info
        if cluster_info is None:
            cluster_info = pd.DataFrame({"cluster_id": unique_unit_ids})
            cluster_info["group"] = ["unsorted"] * len(unique_unit_ids)
        


        if exclude_cluster_groups is not None:
            if isinstance(exclude_cluster_groups, int):
                cluster_info = cluster_info.query(f"group != '{exclude_cluster_groups}'")
            elif isinstance(exclude_cluster_groups, list):
                if len(exclude_cluster_groups) > 0:
                    for exclude_group in exclude_cluster_groups:
                        cluster_info = cluster_info.query(f"group != '{exclude_group}'")


        print('1,  ', cluster_info["unitType"].unique())

        if exclude_unitTypes is not None:
            cluster_info["unitType"] = cluster_info["unitType"].fillna(-1).astype(int)
            
            if isinstance(exclude_unitTypes, (int, np.integer)):
                cluster_info = cluster_info[cluster_info["unitType"] != exclude_unitTypes]
            elif isinstance(exclude_unitTypes, list):
                cluster_info = cluster_info[~cluster_info["unitType"].isin(exclude_unitTypes)]

        if exclude_unitTypes is not None:
            print(cluster_info["unitType"].unique())
            if isinstance(exclude_unitTypes, str):
                cluster_info = cluster_info.query(f"unitType != {exclude_unitTypes}")
            elif isinstance(exclude_unitTypes, list):
                if len(exclude_unitTypes) > 0:
                    for exclude_unitType in exclude_unitTypes:
                        cluster_info = cluster_info.query(f"unitType != {exclude_unitType}")

        if keep_good_only and "KSLabel" in cluster_info.columns:
            cluster_info = cluster_info.query("KSLabel == 'good'")

        if "cluster_id" not in cluster_info.columns:
            assert "id" in cluster_info.columns, "Couldn't find cluster ids in the tsv files!"
            cluster_info.loc[:, "cluster_id"] = cluster_info["id"].values
            del cluster_info["id"]

        if remove_empty_units:
            cluster_info = cluster_info.query(f"cluster_id in {unique_unit_ids}")

        # update spike clusters and times values
        bad_clusters = [clust for clust in clust_id if clust not in cluster_info["cluster_id"].values]
        spike_clusters_clean_idxs = ~np.isin(spike_clusters, bad_clusters)
        spike_clusters_clean = spike_clusters[spike_clusters_clean_idxs]
        spike_times_clean = spike_times[spike_clusters_clean_idxs]

        if "si_unit_id" in cluster_info.columns:
            unit_ids = cluster_info["si_unit_id"].values

            if np.all(np.isnan(unit_ids)):
                max_si_unit_id = -1
            else:
                max_si_unit_id = int(np.nanmax(unit_ids))

            for i, (phy_id, si_id) in enumerate(
                zip(cluster_info["cluster_id"].values, cluster_info["si_unit_id"].values)
            ):
                if np.isnan(si_id) or np.count_nonzero(cluster_info["si_unit_id"].values == si_id) != 1:
                    max_si_unit_id += 1
                    new_si_id = int(max_si_unit_id)
                else:
                    new_si_id = si_id
                unit_ids[i] = new_si_id

            # Little hack to replace values in spike_clusters_clean to spike_clusters_new very efficiently.
            from_values = cluster_info["cluster_id"].values
            sort_idx = np.argsort(from_values)
            idx = np.searchsorted(from_values, spike_clusters_clean, sorter=sort_idx)
            spike_clusters_new = unit_ids[sort_idx][idx]

            unit_ids = unit_ids.astype(int)
            spike_clusters_clean = spike_clusters_new
            del cluster_info["si_unit_id"]
        else:
            unit_ids = cluster_info["cluster_id"].values

        BaseSorting.__init__(self, sampling_frequency, unit_ids)
        self.extra_requirements.append("pandas")

        for prop_name in cluster_info.columns:
            if prop_name in ["chan_grp", "ch_group", "channel_group"]:
                self.set_property(key="group", values=cluster_info[prop_name])
            elif prop_name == "cluster_id":
                self.set_property(key="original_cluster_id", values=cluster_info[prop_name])
            elif prop_name == "group":
                # rename group property to 'quality'
                values = cluster_info[prop_name].values.astype("str")
                self.set_property(key="quality", values=values)
            else:
                if load_all_cluster_properties:
                    # pandas loads strings with empty values as objects with NaNs
                    prop_dtype = None
                    if cluster_info[prop_name].values.dtype.kind == "O":
                        for value in cluster_info[prop_name].values:
                            if isinstance(value, (np.floating, float)) and np.isnan(
                                value
                            ):  # Blank values are encoded as 'NaN'.
                                continue

                            prop_dtype = type(value)
                            break
                        if prop_dtype is not None:
                            values_ = cluster_info[prop_name].values.astype(prop_dtype)
                        else:
                            # Could not find a valid dtype for the column. Skip it.
                            continue
                    else:
                        values_ = cluster_info[prop_name].values
                    self.set_property(key=prop_name, values=values_)

        self.annotate(phy_folder=str(phy_folder.resolve()))

        self.add_sorting_segment(PhySortingSegment(spike_times_clean, spike_clusters_clean))


class PhySortingSegment(BaseSortingSegment):
    def __init__(self, all_spikes, all_clusters):
        BaseSortingSegment.__init__(self)
        self._all_spikes = all_spikes
        self._all_clusters = all_clusters

    def get_unit_spike_train(self, unit_id, start_frame, end_frame):
        start = 0 if start_frame is None else np.searchsorted(self._all_spikes, start_frame, side="left")
        end = (
            len(self._all_spikes) if end_frame is None else np.searchsorted(self._all_spikes, end_frame, side="left")
        )  # Exclude end frame

        spike_times = self._all_spikes[start:end][self._all_clusters[start:end] == unit_id]
        return np.atleast_1d(spike_times.copy().squeeze())


class PhySortingExtractor(BasePhyKilosortSortingExtractor):
    """Load Phy format data as a sorting extractor.

    Parameters
    ----------
    folder_path : str or Path
        Path to the output Phy folder (containing the params.py).
    exclude_cluster_groups : list or str, default: None
        Cluster groups to exclude (e.g. "noise" or ["noise", "mua"]).
    load_all_cluster_properties : bool, default: True
        If True, all cluster properties are loaded from the tsv/csv files.

    Returns
    -------
    extractor : PhySortingExtractor
        The loaded Sorting object.
    """

    def __init__(
        self,
        folder_path: Path | str,
        exclude_cluster_groups: Optional[list[str] | str] = None,
        load_all_cluster_properties: bool = True,
    ):
        BasePhyKilosortSortingExtractor.__init__(
            self,
            folder_path,
            exclude_cluster_groups,
            keep_good_only=False,
            load_all_cluster_properties=load_all_cluster_properties,
        )

        self._kwargs = {
            "folder_path": str(Path(folder_path).absolute()),
            "exclude_cluster_groups": exclude_cluster_groups,
        }


class KiloSortSortingExtractor(BasePhyKilosortSortingExtractor):
    """Load Kilosort format data as a sorting extractor.

    Parameters
    ----------
    folder_path : str or Path
        Path to the output Phy folder (containing the params.py).
    keep_good_only : bool, default: True
        Whether to only keep good units.
        If True, only Kilosort-labeled 'good' units are returned.
    remove_empty_units : bool, default: True
        If True, empty units are removed from the sorting extractor.

    Returns
    -------
    extractor : KiloSortSortingExtractor
        The loaded Sorting object.
    """

    def __init__(self, folder_path: Path | str, exclude_unitTypes: Optional[list[str] | str] = None, keep_good_only: bool = False, remove_empty_units: bool = True):
        BasePhyKilosortSortingExtractor.__init__(
            self,
            folder_path,
            exclude_cluster_groups=None,
            exclude_unitTypes=exclude_unitTypes,
            keep_good_only=keep_good_only,
            remove_empty_units=remove_empty_units,
        )

        self._kwargs = {"folder_path": str(Path(folder_path).absolute()), "keep_good_only": keep_good_only}


read_phy = define_function_from_class(source_class=PhySortingExtractor, name="read_phy")
read_kilosort = define_function_from_class(source_class=KiloSortSortingExtractor, name="read_kilosort")



def compute_waveform_similarity_convolution(
    wf1: np.ndarray,
    wf2: np.ndarray,
    analyzer_for_wf1: "si.SortingAnalyzer",
    analyzer_for_wf2: "si.SortingAnalyzer",
    unit_id: int
) -> float:
    """
    Calculates the similarity between two waveforms on their respective main channels
    using cross-correlation (which is equivalent to convolution with one signal reversed)
    with custom normalization.
    This method allows for small time shifts by taking the maximum of the cross-correlation.
    Amplitude differences are preserved in the similarity measure.

    Parameters
    ----------
    wf1 : np.ndarray
        The first waveform (e.g., behavioral median template).
        Expected shape: (num_samples, num_channels)
    wf2 : np.ndarray
        The second waveform (e.g., tagging median template).
        Expected shape: (num_samples, num_channels)
    analyzer_for_wf1 : si.SortingAnalyzer
        The SortingAnalyzer object corresponding to wf1, used to get the main channel.
    analyzer_for_wf2 : si.SortingAnalyzer
        The SortingAnalyzer object corresponding to wf2, used to get the main channel.
    unit_id : int
        The unit ID for which to compare the waveforms.

    Returns
    -------
    float
        The similarity score (custom-normalized convolution/cross-correlation).
        Values typically range from -1 to 1, where 1 indicates a perfect match in shape and amplitude
        (potentially with a time shift). Negative values indicate anti-correlation in shape.
    """

    if wf1.shape != wf2.shape:
        raise ValueError(f"Waveform shapes must match. Got wf1 shape {wf1.shape} and wf2 shape {wf2.shape}")

    # Get the main channel for wf1
    all_channel_ids_wf1 = analyzer_for_wf1.recording.get_channel_ids()
    peak_amplitudes_per_channel_wf1 = np.max(np.abs(wf1), axis=0)
    peak_channel_local_idx_in_template_wf1 = np.argmax(peak_amplitudes_per_channel_wf1)
    main_ch_global_id_wf1 = all_channel_ids_wf1[peak_channel_local_idx_in_template_wf1]
    main_ch_idx_wf1 = np.where(all_channel_ids_wf1 == main_ch_global_id_wf1)[0][0]

    # Get the main channel for wf2
    all_channel_ids_wf2 = analyzer_for_wf2.recording.get_channel_ids()
    peak_amplitudes_per_channel_wf2 = np.max(np.abs(wf2), axis=0)
    peak_channel_local_idx_in_template_wf2 = np.argmax(peak_amplitudes_per_channel_wf2)
    main_ch_global_id_wf2 = all_channel_ids_wf2[peak_channel_local_idx_in_template_wf2]
    main_ch_idx_wf2 = np.where(all_channel_ids_wf2 == main_ch_global_id_wf2)[0][0]
    
    # Extract the main channel waveform data
    channel_wf1 = wf1[:, main_ch_idx_wf1]
    channel_wf2 = wf2[:, main_ch_idx_wf2]

    # Calculate the cross-correlation (which is essentially convolution)
    # Using 'full' mode to get the full range of overlaps, then taking the max
    # Correlate(a, v) is defined as sum_n a[n+k] * v[n]
    # For similarity, we are interested in how well one signal matches the reversed version of the other,
    # or simply how well they align. np.correlate is often used for this.
    # Note: scipy.signal.correlate is generally preferred over numpy.correlate for performance and options.
    # It performs cross-correlation, which is equivalent to convolution of a with v[::-1].
    convolution_result = correlate(channel_wf1, channel_wf2, mode='full')
    
    # The similarity score will be the maximum value of the convolution result.
    # This maximum value corresponds to the best alignment (least shifted) between the two waveforms.
    convolution_peak_value = np.max(convolution_result)

    # Custom Normalization: Divide by the maximum energy (sum of squares) of the two waveforms
    # This normalization is applied to the individual waveforms, not the convolution result directly,
    # to maintain amplitude sensitivity.
    energy_wf1 = np.sum(channel_wf1**2)
    energy_wf2 = np.sum(channel_wf2**2)
    norm_factor = np.maximum(energy_wf1, energy_wf2)

    # Handle edge case: if both waveforms are completely flat (all zeros)
    if norm_factor == 0:
        if np.all(channel_wf1 == 0) and np.all(channel_wf2 == 0):
            return 1.0 # Perfect match (both shape and amplitude are perfectly zero)
        else:
            return 0.0 # One is zero, the other is not, thus no similarity

    # Normalize the peak convolution value
    similarity_score = convolution_peak_value / norm_factor
    
    return similarity_score
