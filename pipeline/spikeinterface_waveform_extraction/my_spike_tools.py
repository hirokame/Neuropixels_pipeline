import numpy as np
from spikeinterface_v2.core import BaseSorting, BaseRecording
from typing import List, Tuple
import matplotlib.pyplot as plt
from pathlib import Path

from scipy.signal import correlate 
## Import libraries
import sys
from pathlib import Path
import numpy as np 
from pathlib import Path
from joblib import Parallel, delayed
import os
from scipy.ndimage import gaussian_filter
import numbers
import warnings

import matplotlib.pyplot as plt
from pprint import pprint

import numpy as np
import pandas as pd

from IPython.display import HTML
from pathlib import Path
import os
from tkinter import Tk
from tkinter import filedialog
# import spikeinterface as si
import spikeinterface_v2.core as sc
import spikeinterface_v2.full as si

def create_windows_from_events(
    stim_sec: np.ndarray,    
    tTurn_sec: float,                    
    pre_stim: float,      
    post_stim: float        
) -> List[Tuple[float, float]]:
    
    assert pre_stim < 0, "pre_stim must be negative."
    assert post_stim > 0, "post_stim must be positive."

    event_times_adjusted_sec = stim_sec - tTurn_sec
    
    windows_list: List[Tuple[float, float]] = []
    for event_adj_sec in event_times_adjusted_sec:
        win_start_adj = event_adj_sec + pre_stim
        win_end_adj   = event_adj_sec + post_stim
        windows_list.append((win_start_adj, win_end_adj))
            
    return windows_list

def combine_event_windows(
    *lists_of_windows: List[Tuple[float, float]], 
    sort_final_list: bool = True,
    make_unique_final_list: bool = True
) -> List[Tuple[float, float]]:

    combined_windows: List[Tuple[float, float]] = []
    for window_list_item in lists_of_windows:
        if not isinstance(window_list_item, list):
            continue
        for window_tuple in window_list_item:
            if not (isinstance(window_tuple, tuple) and len(window_tuple) == 2 and 
                    all(isinstance(t, (int, float)) for t in window_tuple) and
                    window_tuple[0] < window_tuple[1]): 
               
                continue
            combined_windows.append(window_tuple)

    if not combined_windows:
        return []

    if make_unique_final_list:
        combined_windows = list(set(combined_windows))
    
    if sort_final_list:
        combined_windows.sort(key=lambda x: x[0])
            
    return combined_windows

def select_spikes_by_time_windows(
    sorting: BaseSorting,
    recording: BaseRecording,
    time_windows_sec: list[tuple[float, float]],
    freq: float = None
) -> np.ndarray:

    if not time_windows_sec:
        print("Warning (select_spikes_by_time_windows): No time windows provided. Returning empty array.")
        return np.array([], dtype=int)

    global_spike_vector = sorting.to_spike_vector(concatenated=True)
    if global_spike_vector.size == 0:
        # print("Warning (select_spikes_by_time_windows): Sorting object contains no spikes. Returning empty array.")
        return np.array([], dtype=int)

    # sampling_frequency = sorting.get_sampling_frequency()
    sampling_frequency = freq if freq is not None else recording.get_sampling_frequency()
    if sampling_frequency is None:
        raise ValueError("Sampling frequency must be available in the Sorting object "
                         "to convert sample_index to time in seconds.")

    spike_times_in_seconds = global_spike_vector['sample_index'] / sampling_frequency
    
    overall_selection_mask = np.zeros(global_spike_vector.size, dtype=bool)

    for start_sec, end_sec in time_windows_sec:
        if start_sec >= end_sec:
            print(f"Warning (select_spikes_by_time_windows): Invalid window provided: ({start_sec}, {end_sec}). Skipping.")
            continue
        
        current_window_mask = (spike_times_in_seconds >= start_sec) & \
                              (spike_times_in_seconds <= end_sec)
        
        overall_selection_mask |= current_window_mask


    selected_global_indices = np.flatnonzero(overall_selection_mask)
    
    return selected_global_indices.astype(int) 

# def waveformPrepare_template(analyzer, unit_id, designated=False, use_template=True):
#     """
#     Visualizes waveforms for a given unit. (Simplified for this example)
#     This is a placeholder. Your actual function should be imported.
#     """
#     # print(f"Plotting waveforms for unit {unit_id} ({title}). Designated: {designated}, Use template: {use_template}")
#     # This function would internally create and save a plot.
#     # For this example, we just simulate the call.

#     # Simulate obtaining waveforms and templates
#     waveforms_extension = analyzer.get_extension("designated_waveforms") if designated else analyzer.get_extension("waveforms")
#     waveforms_for_unit = waveforms_extension.get_waveforms_one_unit(unit_id)
#     avg_template = None
#     median_template = None

#     if use_template:
#         templates_extension = analyzer.get_extension("templates")
#         avg_template = templates_extension.get_unit_template(unit_id, "average")
#         median_template = templates_extension.get_unit_template(unit_id, "median")
#     else:
#         avg_template = np.mean(waveforms_for_unit, axis=0)
#         median_template = np.median(waveforms_for_unit, axis=0)
    
#     # Simulate main channel index (replace with actual logic from your waveformVisualization_template)
#     peak_amplitudes_per_channel = np.max(np.abs(avg_template), axis=0)
#     main_ch_idx = np.argmax(peak_amplitudes_per_channel)

    
    
#     return avg_template[:, main_ch_idx], median_template[:, main_ch_idx], waveforms_for_unit[:, :, main_ch_idx] # Return main channel data for similarity

def waveformPrepare_template(
    analyzer, # Type: sc.SortingAnalyzer if using spikeinterface
    unit_id: int,
    designated: bool = False,
    use_template: bool = True,
    max_individual_spikes: int = 4 # Parameter to control how many individual spikes to return
):
    """
    Extracts average, median, and a selection of individual waveforms for the main channel of a given unit.
    This function processes waveform data without performing any plotting.

    Parameters
    ----------
    analyzer : SortingAnalyzer
        The loaded SortingAnalyzer object containing waveform and template extensions.
    unit_id : int or str
        The ID of the neuron unit to extract data for.
    designated : bool, default: False
        If True, fetches waveforms from the "designated_waveforms" extension; otherwise, from "waveforms".
    use_template : bool, default: True
        If True, loads pre-computed average and median templates from the "templates" extension.
        If False, computes average and median directly from all individual spikes for the unit.
    max_individual_spikes : int, default: 4
        The maximum number of individual waveforms to return. If None, all available individual waveforms
        (on the main channel) are returned.

    Returns
    -------
    tuple: (average_template_main_channel, median_template_main_channel, individual_waveforms_main_channel)
        - average_template_main_channel (np.ndarray): The average waveform on the main channel (num_samples,).
        - median_template_main_channel (np.ndarray): The median waveform on the main channel (num_samples,).
        - individual_waveforms_main_channel (np.ndarray): A selection of individual waveforms
          on the main channel (max_individual_spikes, num_samples).
        Returns (None, None, None) if no waveforms are found for the unit.
    """
    waveforms_extension = analyzer.get_extension("designated_waveforms") if designated else analyzer.get_extension("waveforms")
    if waveforms_extension is None:
        raise ValueError("Please compute the 'waveforms' or 'designated_waveforms' extension first.")

    templates_extension = None
    if use_template:
        templates_extension = analyzer.get_extension("templates")
        if templates_extension is None:
            raise ValueError("Please compute the 'templates' extension first if use_template is True.")
    else:
        # Note: If not using pre-computed templates, templates_extension might still be accessed
        # by the original function's logic, but avg/median are computed from waveforms_for_unit.
        # This line keeps the structure similar to the original for clarity, though it's less critical.
        templates_extension = analyzer.get_extension("designated_templates") 
        print("Using designated_templates for potential fallback template computation if needed.")


    # waveforms_for_unit has shape (num_spikes_for_unit, num_samples, num_channels_recording)
    waveforms_for_unit = waveforms_extension.get_waveforms_one_unit(unit_id, force_dense=True)

    num_spikes_for_unit = waveforms_for_unit.shape[0]
    print(f"Number of spikes for unit {unit_id}: {num_spikes_for_unit}")
    # print(f"Waveforms shape for unit {unit_id}: {waveforms_for_unit.shape}") # Debugging shape

    if num_spikes_for_unit == 0:
        print(f"Warning: No waveforms found for unit_id: {unit_id}. Returning None for waveform data.")
        return None, None, None

    # --- Determine the main channel ---
    # Temporarily calculate average template from waveforms_for_unit for main channel determination
    # This ensures consistency even if use_template is False.
    temp_avg_template_for_main_channel_detection = np.mean(waveforms_for_unit, axis=0) 

    all_channel_ids = analyzer.recording.get_channel_ids()
    peak_amplitudes_per_channel = np.max(np.abs(temp_avg_template_for_main_channel_detection), axis=0)
    peak_channel_local_idx_in_template = np.argmax(peak_amplitudes_per_channel)
    
    # This `main_ch_plot_index` is the index into the dense (force_dense=True) waveform array's channel dimension.
    main_ch_global_id = all_channel_ids[peak_channel_local_idx_in_template] # Get global ID for clarity
    main_ch_plot_index = np.where(all_channel_ids == main_ch_global_id)[0][0] # Confirm index in dense list

    # --- Get Average and Median Templates ---
    average_template_for_unit_main_channel = None
    median_template_for_unit_main_channel = None

    if use_template:
        try:
            average_template_for_unit_main_channel = templates_extension.get_unit_template(unit_id, operator="average")[:, main_ch_plot_index]
        except ValueError:
            print(f"On-demand computing average template for unit {unit_id}...")
            templates_extension.get_templates(unit_ids=[unit_id], operator="average", save=True)
            average_template_for_unit_main_channel = templates_extension.get_unit_template(unit_id, operator="average")[:, main_ch_plot_index]

        try:
            median_template_for_unit_main_channel = templates_extension.get_unit_template(unit_id, operator="median")[:, main_ch_plot_index]
        except ValueError:
            print(f"On-demand computing median template for unit {unit_id}...")
            templates_extension.get_templates(unit_ids=[unit_id], operator="median", save=True)
            median_template_for_unit_main_channel = templates_extension.get_unit_template(unit_id, operator="median")[:, main_ch_plot_index]
    else: 
        print(f"Calculating average and median from individual spikes for unit {unit_id}...")
        # Extract main channel waveforms first for computation
        waveforms_for_unit_main_channel = waveforms_for_unit[:, :, main_ch_plot_index]
        average_template_for_unit_main_channel = np.mean(waveforms_for_unit_main_channel, axis=0)
        median_template_for_unit_main_channel = np.median(waveforms_for_unit_main_channel, axis=0)

    # --- Select Individual Waveforms for Main Channel ---
    individual_waveforms_main_channel = waveforms_for_unit[:, :, main_ch_plot_index]

    spikes_to_return_indices = None
    if max_individual_spikes is None or max_individual_spikes >= num_spikes_for_unit:
        spikes_to_return_indices = np.arange(num_spikes_for_unit)
    else:
        # Uniformly sample spikes for return
        spikes_to_return_indices = np.linspace(0, num_spikes_for_unit - 1, max_individual_spikes, dtype=int)
    
    # Return only the selected individual waveforms on the main channel
    selected_individual_waveforms_main_channel = individual_waveforms_main_channel[spikes_to_return_indices]

    return average_template_for_unit_main_channel, median_template_for_unit_main_channel, selected_individual_waveforms_main_channel



def waveformVisualization_template(analyzer, unit_id, title, main_channel=True, max_subplots=None, save_path=None, designated=False, use_template=True):
    """
    Visualizes waveforms for a given unit.
    Plots the average and median templates in the first row (two columns),
    followed by individual waveforms arranged in subsequent rows (two columns).

    Parameters
    ----------
    analyzer : SortingAnalyzer
        The loaded SortingAnalyzer object.
    unit_id : int or str
        The ID of the neuron unit to plot.
    title : str
        The overall title for the plot.
    main_channel : bool, default: True
        If True, only the main channel waveforms are plo
        tted; otherwise, all channels are plotted.
    max_subplots : int or None, default: None
        The maximum number of individual waveforms to plot. If None, all waveforms are plotted.
    save_path : str or Path or None, default: None
        If provided, the plot will be saved to the specified path.
    designated : bool, default: False
        If True, fetches waveforms from the "designated_waveforms" extension; otherwise, from "waveforms".
    use_template : bool, default: True
        If True, loads pre-computed average and median templates from the "templates" extension.
        If False, computes average and median directly from all individual spikes for the unit.
    """

    if waveforms_extension := analyzer.get_extension("designated_waveforms") if designated else analyzer.get_extension("waveforms"):
        pass # Extension found
    else:
        raise ValueError("Please compute the 'waveforms' or 'designated_waveforms' extension first.")

    templates_extension = None
    # if templates_extension is None and use_template: # Only require templates_extension if use_template is True
    #     raise ValueError("Please compute the 'templates' extension first if use_template is True.")
    
    # if not use_template:
    #     template_extension = analyzer.get_extension("designated_template")
    if use_template:
        templates_extension = analyzer.get_extension("templates")
        if templates_extension is None:
            raise ValueError("Please compute the 'templates' extension first.")
    else:
        templates_extension = analyzer.get_extension("designated_templates")
        print("Using designated_template for average and median computation.")


    # waveforms_for_unit should be (num_spikes_for_unit, num_samples, num_channels_recording)
    waveforms_for_unit = waveforms_extension.get_waveforms_one_unit(unit_id, force_dense=True)

    # Get used_spikes_all, whether from designated or random
    if "used_spikes" in waveforms_extension.data and waveforms_extension.data["used_spikes"] is not None:
        used_spikes_all = waveforms_extension.data["used_spikes"]
    else:
        random_spikes_extension = analyzer.get_extension("random_spikes")
        if random_spikes_extension is None:
            raise ValueError("Please compute the 'random_spikes' extension first.")
        used_spikes_all = random_spikes_extension.get_random_spikes()

    target_unit_internal_index = analyzer.sorting.id_to_index(unit_id)
    used_spikes_for_unit = used_spikes_all[used_spikes_all['unit_index'] == target_unit_internal_index]

    num_spikes_for_unit = waveforms_for_unit.shape[0]
    print(f"Number of spikes for unit {unit_id}: {num_spikes_for_unit}")
    print(waveforms_for_unit.shape)

    if num_spikes_for_unit == 0:
        print(f"Warning: No waveforms found for unit_id: {unit_id}")
        return

    if use_template:
    # if True:
        try:
            average_template_for_unit = templates_extension.get_unit_template(unit_id, operator="average")
        except ValueError:
            print(f"On-demand computing average template for unit {unit_id}...")
            templates_extension.get_templates(unit_ids=[unit_id], operator="average", save=True)
            average_template_for_unit = templates_extension.get_unit_template(unit_id, operator="average")

        try:
            median_template_for_unit = templates_extension.get_unit_template(unit_id, operator="median")
        except ValueError:
            print(f"On-demand computing median template for unit {unit_id}...")
            templates_extension.get_templates(unit_ids=[unit_id], operator="median", save=True)
            median_template_for_unit = templates_extension.get_unit_template(unit_id, operator="median")
        
        num_samples_in_template = average_template_for_unit.shape[0]
        ms_before = templates_extension.params["ms_before"]
        ms_after = templates_extension.params["ms_after"]
        time_axis = np.linspace(-ms_before, ms_after, num_samples_in_template)

    else: 
        print(f"Calculating average and median from individual spikes for unit {unit_id}...")
        average_template_for_unit = np.mean(waveforms_for_unit, axis=0)
        median_template_for_unit = np.median(waveforms_for_unit, axis=0)

        num_samples_in_template = waveforms_for_unit.shape[1]
        ms_before = waveforms_extension.params["ms_before"]
        ms_after = waveforms_extension.params["ms_after"]
        time_axis = np.linspace(-ms_before, ms_after, num_samples_in_template)


    if max_subplots is None or max_subplots >= num_spikes_for_unit:
        spikes_to_plot_indices = np.arange(num_spikes_for_unit)
    else:
        spikes_to_plot_indices = np.linspace(0, num_spikes_for_unit - 1, max_subplots, dtype=int)

    num_single_waveform_plots = len(spikes_to_plot_indices)


    num_total_channels_recording = analyzer.recording.get_num_channels()
    all_channel_ids = analyzer.recording.get_channel_ids()

    plot_channel_indices_to_use = None

    peak_amplitudes_per_channel = np.max(np.abs(average_template_for_unit), axis=0)
    peak_channel_local_idx_in_template = np.argmax(peak_amplitudes_per_channel)
    main_ch_global_id = all_channel_ids[peak_channel_local_idx_in_template]
    main_ch_plot_index = np.where(all_channel_ids == main_ch_global_id)[0][0] # Index in the dense channel list

    if main_channel:
        plot_channel_indices_to_use = [main_ch_plot_index]
    else:
        plot_channel_indices_to_use = np.arange(num_total_channels_recording)
    
    total_rows = 1 + int(np.ceil(num_single_waveform_plots / 2)) 
    # total_rows = 1 + int(np.ceil(max_subplots / 2))
    
    fig = plt.figure(figsize=(10, total_rows * 2.5))

    gs = fig.add_gridspec(nrows=total_rows, ncols=2, height_ratios=[1] + [2]*int(np.ceil(num_single_waveform_plots/2)))

    ax_avg_template = fig.add_subplot(gs[0, 0])
    ax_median_template = fig.add_subplot(gs[0, 1])

    single_waveform_axes = []
    for i in range(num_single_waveform_plots):
        row_idx = 1 + (i // 2)
        col_idx = i % 2
        ax_single = fig.add_subplot(gs[row_idx, col_idx])
        single_waveform_axes.append(ax_single)

    for ch_idx in plot_channel_indices_to_use:
        ch_global_id = all_channel_ids[ch_idx]
        ax_avg_template.plot(time_axis, average_template_for_unit[:, ch_idx], )
    ax_avg_template.set_title(f"Unit {unit_id} Average Template", fontsize=10)
    ax_avg_template.set_xlabel("Time (ms)", fontsize=8)
    ax_avg_template.set_ylabel("Amplitude", fontsize=8)
    ax_avg_template.axvline(0, color='gray', linestyle='--', alpha=0.7)
    ax_avg_template.tick_params(axis='both', which='major', labelsize=7)
    if not main_channel and len(plot_channel_indices_to_use) > 1:
        ax_avg_template.legend(fontsize='x-small', ncol=2, loc='upper left')
    ax_avg_template.grid(True, linestyle=':', alpha=0.6)
    for spine in ax_avg_template.spines.values():
        spine.set_visible(False)


    for ch_idx in plot_channel_indices_to_use:
        ch_global_id = all_channel_ids[ch_idx]
        ax_median_template.plot(time_axis, median_template_for_unit[:, ch_idx], )
    ax_median_template.set_title(f"Unit {unit_id} Median Template", fontsize=10)
    ax_median_template.set_xlabel("Time (ms)", fontsize=8)
    ax_median_template.set_ylabel("Amplitude", fontsize=8)
    ax_median_template.axvline(0, color='gray', linestyle='--', alpha=0.7)
    ax_median_template.tick_params(axis='both', which='major', labelsize=7)
    if not main_channel and len(plot_channel_indices_to_use) > 1:
        ax_median_template.legend(fontsize='x-small', ncol=2, loc='upper left')
    ax_median_template.grid(True, linestyle=':', alpha=0.6)
    for spine in ax_median_template.spines.values():
        spine.set_visible(False)


    for i, spike_idx_in_unit_waveforms in enumerate(spikes_to_plot_indices):
        ax = single_waveform_axes[i]
        waveform = waveforms_for_unit[spike_idx_in_unit_waveforms]

        spike_info = used_spikes_for_unit[spike_idx_in_unit_waveforms]

        if len(plot_channel_indices_to_use) == 1:
            ch_to_plot = plot_channel_indices_to_use[0]
            if ch_to_plot < waveform.shape[1]:
                ax.plot(time_axis, waveform[:, ch_to_plot], color='C2')
            else:
                print(f"Warning: Attempted to plot channel {ch_to_plot} for individual waveform, but waveform only has {waveform.shape[1]} channels. Skipping this channel for spike {spike_info['sample_index']}.")
                continue
            ax.set_title(f"Spike {spike_info['sample_index']}", fontsize=8)
        else:
            for ch_idx in plot_channel_indices_to_use:
                if ch_idx < waveform.shape[1]:
                    ax.plot(time_axis, waveform[:, ch_idx], alpha=0.7)
                else:
                    pass
            ax.set_title(f"Spike {spike_info['sample_index']}", fontsize=8)

        ax.set_xlabel("Time (ms)", fontsize=7)
        ax.set_ylabel("Amplitude", fontsize=7)
        ax.tick_params(axis='both', which='major', labelsize=6)
        ax.axvline(0, color='gray', linestyle='--', alpha=0.7)
        ax.grid(True, linestyle=':', alpha=0.6)
        for spine in ax.spines.values():
            spine.set_visible(False)
        
    fig.suptitle(f"Unit {unit_id} Waveform Visualization ({title})_{num_spikes_for_unit}", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    fig_name = f"unit_{unit_id}_waveforms_{title}_{num_spikes_for_unit}.png"
    if save_path:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        fig_name = save_path / fig_name
        print(f"Saving figure to: {fig_name}")
        plt.savefig(fig_name)


def compute_waveform_similarity_dot_product(
    wf1: np.ndarray,
    wf2: np.ndarray,
    analyzer_for_wf1: "si.SortingAnalyzer",
    analyzer_for_wf2: "si.SortingAnalyzer",
    unit_id: int
) -> float:
    """
    Calculates the similarity between two waveforms on their respective main channels
    using the dot product with custom normalization.
    This method assumes waveforms are already aligned and does not account for time shifts.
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
        The similarity score (custom-normalized dot product).
        Values typically range from -1 to 1, where 1 indicates a perfect match in shape and amplitude.
        Negative values indicate anti-correlation in shape.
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

    # Calculate the dot product
    dot_product_value = np.sum(channel_wf1 * channel_wf2)

    # Custom Normalization: Divide by the maximum energy (sum of squares) of the two waveforms
    mod_wf1 = np.sum(channel_wf1**2)
    mod_wf2 = np.sum(channel_wf2**2)
    norm_factor = np.maximum(mod_wf1, mod_wf2)

    # Handle edge case: if both waveforms are completely flat (all zeros)
    if norm_factor == 0:
        if np.all(channel_wf1 == 0) and np.all(channel_wf2 == 0):
            return 1.0 # Perfect match (both shape and amplitude are perfectly zero)
        else:
            return 0.0 # One is zero, the other is not, thus no similarity

    similarity_score = dot_product_value / norm_factor
    
    return similarity_score




def compute_waveform_similarity_convolution(
    wf1: np.ndarray,
    wf2: np.ndarray,
    analyzer_for_wf1, # Type: sc.SortingAnalyzer if using spikeinterface
    analyzer_for_wf2, # Type: sc.SortingAnalyzer if using spikeinterface
    unit_id: int, # unit_id is not directly used in the similarity calculation logic itself after main channel extraction
    use_main_channel: bool = False # New parameter
) -> float:
    """
    Calculates the similarity between two waveforms using cross-correlation with custom normalization.
    This method allows for small time shifts by taking the maximum of the cross-correlation.
    Amplitude differences are preserved in the similarity measure.

    Parameters
    ----------
    wf1 : np.ndarray
        The first waveform.
        Expected shape: (num_samples, num_channels) if use_main_channel=False,
        or (num_samples,) if use_main_channel=True.
    wf2 : np.ndarray
        The second waveform.
        Expected shape: (num_samples, num_channels) if use_main_channel=False,
        or (num_samples,) if use_main_channel=True.
    analyzer_for_wf1 : SortingAnalyzer
        The SortingAnalyzer object corresponding to wf1, used to get the main channel
        if use_main_channel is False.
    analyzer_for_wf2 : SortingAnalyzer
        The SortingAnalyzer object corresponding to wf2, used to get the main channel
        if use_main_channel is False.
    unit_id : int or str
        The unit ID for which to compare the waveforms. (Primarily for context/logging, not
        directly used in the core calculation if use_main_channel is True).
    use_main_channel : bool, default: False
        If True, assumes wf1 and wf2 are already single-channel main waveforms and proceeds
        directly to convolution. If False, extracts the main channel from the input multi-channel
        waveforms before convolution.

    Returns
    -------
    float
        The similarity score (custom-normalized convolution/cross-correlation).
        Values typically range from -1 to 1, where 1 indicates a perfect match in shape and amplitude
        (potentially with a time shift). Negative values indicate anti-correlation in shape.
    """

    if not use_main_channel:
        # If not already main channel, expect multi-channel input
        if wf1.ndim != 2 or wf2.ndim != 2:
            raise ValueError(
                f"When use_main_channel is False, wf1 and wf2 must be 2D (num_samples, num_channels). "
                f"Got wf1 dim {wf1.ndim} and wf2 dim {wf2.ndim}."
            )
        if wf1.shape != wf2.shape:
             raise ValueError(f"Waveform shapes must match when use_main_channel is False. Got wf1 shape {wf1.shape} and wf2 shape {wf2.shape}")

        # Get the main channel for wf1
        all_channel_ids_wf1 = analyzer_for_wf1.recording.get_channel_ids()
        peak_amplitudes_per_channel_wf1 = np.max(np.abs(wf1), axis=0)
        peak_channel_local_idx_in_template_wf1 = np.argmax(peak_amplitudes_per_channel_wf1)
        # main_ch_global_id_wf1 = all_channel_ids_wf1[peak_channel_local_idx_in_template_wf1] # Not directly used for indexing
        main_ch_idx_wf1 = peak_channel_local_idx_in_template_wf1 # This is the index in the dense channel list

        # Get the main channel for wf2
        all_channel_ids_wf2 = analyzer_for_wf2.recording.get_channel_ids()
        peak_amplitudes_per_channel_wf2 = np.max(np.abs(wf2), axis=0)
        peak_channel_local_idx_in_template_wf2 = np.argmax(peak_amplitudes_per_channel_wf2)
        # main_ch_global_id_wf2 = all_channel_ids_wf2[peak_channel_local_idx_in_template_wf2]
        main_ch_idx_wf2 = peak_channel_local_idx_in_template_wf2

        # Extract the main channel waveform data
        channel_wf1 = wf1[:, main_ch_idx_wf1]
        channel_wf2 = wf2[:, main_ch_idx_wf2]
    else:
        # If use_main_channel is True, assume inputs are already single-channel
        if wf1.ndim != 1 or wf2.ndim != 1:
            raise ValueError(
                f"When use_main_channel is True, wf1 and wf2 must be 1D (num_samples,). "
                f"Got wf1 dim {wf1.ndim} and wf2 dim {wf2.ndim}."
            )
        if wf1.shape != wf2.shape:
            # For 1D arrays, ensure lengths match for direct correlation
            # Truncate to the minimum length if they don't match, as done in previous iterations.
            print(f"wf1 length: {wf1.shape}, wf2 length: {wf2.shape}. Truncating to minimum length.")
            min_len = min(wf1.shape[0], wf2.shape[0])
            channel_wf1 = wf1[:min_len]
            channel_wf2 = wf2[:min_len]
        else:
            channel_wf1 = wf1
            channel_wf2 = wf2


    convolution_result = correlate(channel_wf1, channel_wf2, mode='full')
    convolution_peak_value = np.max(convolution_result)

    mod_wf1 = np.sum(channel_wf1**2)
    mod_wf2 = np.sum(channel_wf2**2)
    norm_factor = np.sqrt(mod_wf1 * mod_wf2)

    if norm_factor == 0:
        if np.all(channel_wf1 == 0) and np.all(channel_wf2 == 0):
            return 1.0 
        else:
            return 0.0 

    similarity_score = convolution_peak_value / norm_factor
    
    return similarity_score
