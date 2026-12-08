"""
Implement AnalyzerExtension that are essential and imported in core
  * ComputeRandomSpikes
  * ComputeWaveforms
  * ComputeTemplates
Theses two classes replace the WaveformExtractor

It also implements:
  * ComputeNoiseLevels which is very convenient to have
"""

import warnings

import numpy as np

from .sortinganalyzer import AnalyzerExtension, register_result_extension
from .waveform_tools import extract_waveforms_to_single_buffer, estimate_templates_with_accumulator
from .recording_tools import get_noise_levels
from .template import Templates
from .sorting_tools import random_spikes_selection


class ComputeRandomSpikes(AnalyzerExtension):
    """
    AnalyzerExtension that select somes random spikes.
    This allows for a subsampling of spikes for further calculations and is important
    for managing that amount of memory and speed of computation in the analyzer.

    This will be used by the `waveforms`/`templates` extensions.

    This internally uses `random_spikes_selection()` parameters.

    Parameters
    ----------
    method : "uniform" | "all", default: "uniform"
        The method to select the spikes
    max_spikes_per_unit : int, default: 500
        The maximum number of spikes per unit, ignored if method="all"
    margin_size : int, default: None
        A margin on each border of segments to avoid border spikes, ignored if method="all"
    seed : int or None, default: None
        A seed for the random generator, ignored if method="all"

    Returns
    -------
    random_spike_indices: np.array
        The indices of the selected spikes
    """

    extension_name = "random_spikes"
    depend_on = []
    need_recording = False
    use_nodepipeline = False
    need_job_kwargs = False

    def _run(self, verbose=False):

        self.data["random_spikes_indices"] = random_spikes_selection(
            self.sorting_analyzer.sorting,
            num_samples=self.sorting_analyzer.rec_attributes["num_samples"],
            **self.params,
        )
        print('random run, ', self.data["random_spikes_indices"])

    def _set_params(self, method="uniform", max_spikes_per_unit=500, margin_size=None, seed=None):
        params = dict(method=method, max_spikes_per_unit=max_spikes_per_unit, margin_size=margin_size, seed=seed)
        return params

    def _select_extension_data(self, unit_ids):
        random_spikes_indices = self.data["random_spikes_indices"]

        spikes = self.sorting_analyzer.sorting.to_spike_vector()

        keep_unit_indices = np.flatnonzero(np.isin(self.sorting_analyzer.unit_ids, unit_ids))
        keep_spike_mask = np.isin(spikes["unit_index"], keep_unit_indices)

        selected_mask = np.zeros(spikes.size, dtype=bool)
        selected_mask[random_spikes_indices] = True

        new_data = dict()
        new_data["random_spikes_indices"] = np.flatnonzero(selected_mask[keep_spike_mask])
        return new_data

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask=None, verbose=False, **job_kwargs
    ):
        new_data = dict()
        random_spikes_indices = self.data["random_spikes_indices"]
        if keep_mask is None:
            new_data["random_spikes_indices"] = random_spikes_indices.copy()
        else:
            spikes = self.sorting_analyzer.sorting.to_spike_vector()
            selected_mask = np.zeros(spikes.size, dtype=bool)
            selected_mask[random_spikes_indices] = True
            new_data["random_spikes_indices"] = np.flatnonzero(selected_mask[keep_mask])
        return new_data

    def _get_data(self):
        return self.data["random_spikes_indices"]

    def get_random_spikes(self):
        # utils to get the some_spikes vector
        # use internal cache
        if not hasattr(self, "_some_spikes"):
            spikes = self.sorting_analyzer.sorting.to_spike_vector()
            self._some_spikes = spikes[self.data["random_spikes_indices"]]
        return self._some_spikes

    def get_selected_indices_in_spike_train(self, unit_id, segment_index):
        # useful for WaveformExtractor backwards compatibility
        # In Waveforms extractor "selected_spikes" was a dict (key: unit_id) of list (segment_index) of indices of spikes in spiketrain
        sorting = self.sorting_analyzer.sorting
        random_spikes_indices = self.data["random_spikes_indices"]

        unit_index = sorting.id_to_index(unit_id)
        spikes = sorting.to_spike_vector()
        spike_indices_in_seg = np.flatnonzero(
            (spikes["segment_index"] == segment_index) & (spikes["unit_index"] == unit_index)
        )
        common_element, inds_left, inds_right = np.intersect1d(
            spike_indices_in_seg, random_spikes_indices, return_indices=True
        )
        selected_spikes_in_spike_train = inds_left
        return selected_spikes_in_spike_train


compute_random_spikes = ComputeRandomSpikes.function_factory()
register_result_extension(ComputeRandomSpikes)


class ComputeUserSpecifiedSpikes(AnalyzerExtension):
    """
    AnalyzerExtension that stores and provides a user-defined set of 
    global spike indices. These indices are expected to be pre-computed 
    (e.g., based on time windows or other criteria) and passed as a parameter.
    This extension serves as a provider of "designated/specified spikes" for 
    other extensions, mimicking how ComputeRandomSpikes provides spikes.
    """
    extension_name = "user_specified_spikes"  
    depend_on = []
    need_recording = False
    use_nodepipeline = False
    need_job_kwargs = False

    def _set_params(self, selected_global_indices: np.ndarray = None):
        """
        Parameters
        ----------
        selected_global_indices : Optional[np.ndarray], default: None
            A 1D array of pre-computed global spike indices (row numbers into
            sorting.to_spike_vector(concatenated=True)).
            If None or empty, it means no spikes are specified.
        """
        indices_arr: np.ndarray
        if selected_global_indices is None:
            indices_arr = np.array([], dtype=int)
        elif not isinstance(selected_global_indices, np.ndarray) or selected_global_indices.ndim != 1:
            try:
                indices_arr = np.asarray(selected_global_indices, dtype=int).flatten()
            except ValueError: # pragma: no cover
                raise ValueError("`selected_global_indices` must be a 1D numpy array or "
                                 "convertible to one containing integers.")
        else:
            indices_arr = selected_global_indices

        if not np.issubdtype(indices_arr.dtype, np.integer):
            try:
                indices_arr = indices_arr.astype(int)
            except ValueError: # pragma: no cover
                 raise ValueError("`selected_global_indices` must contain integer-like values.")
        
        if indices_arr.size > 0:
            indices_arr = np.unique(indices_arr) 
        
        params = dict(selected_global_indices=indices_arr)
        return params

    def _run(self, verbose: bool = False):
        # sorting = self.sorting_analyzer.sorting
        # total_spikes_in_sorting = sorting.get_total_num_spikes()
        
        # indices_from_params = self.params["selected_global_indices"]
        
        # # valid_mask = (indices_from_params >= 0) & (indices_from_params < total_spikes_in_sorting)
        # final_valid_indices = indices_from_params

        # if verbose and np.sum(~valid_mask) > 0:
        #     print(f"Extension {self.extension_name}: {np.sum(~valid_mask)} provided global indices "
        #           f"were out of bounds (0 to {total_spikes_in_sorting -1}) and were ignored.")
        
        self.data["user_specified_global_indices"] = self.params["selected_global_indices"] #
        print('spicified run, ', self.data["user_specified_global_indices"])

        # if verbose:
        #     print(f"Extension {self.extension_name}: Stored {final_valid_indices.size} user-specified global spike indices.")

    def _get_data(self) -> np.ndarray:
        return self.data["user_specified_global_indices"]

    def get_indices(self) -> np.ndarray:
        """Returns the validated 1D array of selected global spike indices."""
        if "user_specified_global_indices" not in self.data:
            self.load_data() 
            if "user_specified_global_indices" not in self.data:
                 raise RuntimeError(f"Data 'user_specified_global_indices' not found for extension {self.extension_name}. "
                                    "Ensure the extension has been run or loaded correctly.")
        return self.data["user_specified_global_indices"]

    def get_specified_spikes(self) -> np.ndarray:
        """
        Returns the structured array of spike events corresponding to the
        user-specified global indices.
        """
        if not hasattr(self, "_specified_spikes_cache"):
            selected_indices = self.get_indices() 
            
            default_spike_dtype = np.dtype([('sample_index', 'int64'), ('unit_index', 'int64'), ('segment_index', 'int64')])
            try:
                if self.sorting_analyzer.sorting.get_total_num_spikes() > 0:
                    _idx_for_dtype = np.array([0], dtype=int) 
                    spike_vector_dtype = self.sorting_analyzer.sorting.to_spike_vector(indices=_idx_for_dtype).dtype
                else: 
                    spike_vector_dtype = default_spike_dtype
            except Exception: 
                spike_vector_dtype = default_spike_dtype

            if selected_indices.size == 0:
                self._specified_spikes_cache = np.array([], dtype=spike_vector_dtype)
            else:
                full_spike_vector = self.sorting_analyzer.sorting.to_spike_vector(concatenated=True)
                self._specified_spikes_cache = full_spike_vector[selected_indices]
        
        return self._specified_spikes_cache

    def _select_extension_data(self, unit_ids_to_keep: list):
        original_selected_indices = self.get_indices() 
        if original_selected_indices.size == 0:
            return {"user_specified_global_indices": np.array([], dtype=int)}

        full_spike_vector = self.sorting_analyzer.sorting.to_spike_vector(concatenated=True)
        if full_spike_vector.size == 0 : 
             return {"user_specified_global_indices": np.array([], dtype=int)}

        unit_indices_of_selected_spikes = full_spike_vector[original_selected_indices]['unit_index']
        
        analyzer_unit_ids = self.sorting_analyzer.unit_ids
        internal_unit_indices_to_keep = [self.sorting_analyzer.sorting.id_to_index(uid) 
                                         for uid in unit_ids_to_keep if uid in analyzer_unit_ids]
        
        mask_spikes_to_keep = np.isin(unit_indices_of_selected_spikes, internal_unit_indices_to_keep)
        new_selected_global_indices = original_selected_indices[mask_spikes_to_keep]
        
        if hasattr(self, "_specified_spikes_cache"):
            del self._specified_spikes_cache
            
        return {"user_specified_global_indices": new_selected_global_indices}

    def _merge_extension_data(self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, 
                              keep_mask: np.ndarray = None, verbose: bool = False, **job_kwargs):
        new_data = {}
        current_global_indices = self.get_indices() 

        if keep_mask is not None:
            if current_global_indices.size > 0:
                valid_indices_within_keep_mask = current_global_indices[current_global_indices < keep_mask.size]
                if len(valid_indices_within_keep_mask) < len(current_global_indices) and verbose:
                    print(f"Extension {self.extension_name}: Some selected indices were out of keep_mask bounds during merge.")

                if valid_indices_within_keep_mask.size > 0:
                    relevant_keep_mask_values = keep_mask[valid_indices_within_keep_mask]
                    current_global_indices_filtered = valid_indices_within_keep_mask[relevant_keep_mask_values]
                else:
                    current_global_indices_filtered = np.array([], dtype=int)
                new_data["user_specified_global_indices"] = current_global_indices_filtered
            else:
                new_data["user_specified_global_indices"] = np.array([], dtype=int)
        else: 
            new_data["user_specified_global_indices"] = current_global_indices.copy()
        
        if hasattr(self, "_specified_spikes_cache"): 
            del self._specified_spikes_cache
            
        return new_data

compute_user_specified_spikes = ComputeUserSpecifiedSpikes.function_factory()
register_result_extension(ComputeUserSpecifiedSpikes)


class ComputeWaveforms(AnalyzerExtension):
    """
    AnalyzerExtension that extract some waveforms of each units.

    The sparsity is controlled by the SortingAnalyzer sparsity.

    Parameters
    ----------
    ms_before : float, default: 1.0
        The number of ms to extract before the spike events
    ms_after : float, default: 2.0
        The number of ms to extract after the spike events
    dtype : None | dtype, default: None
        The dtype of the waveforms. If None, the dtype of the recording is used.

    Returns
    -------
    waveforms : np.ndarray
        Array with computed waveforms with shape (num_random_spikes, num_samples, num_channels)
    """

    extension_name = "waveforms"
    depend_on = ["random_spikes"]
    need_recording = True
    use_nodepipeline = False
    need_job_kwargs = True

    @property
    def nbefore(self):
        return int(self.params["ms_before"] * self.sorting_analyzer.sampling_frequency / 1000.0)

    @property
    def nafter(self):
        return int(self.params["ms_after"] * self.sorting_analyzer.sampling_frequency / 1000.0)

    def _run(self, verbose=False, **job_kwargs):
        self.data.clear()

        recording = self.sorting_analyzer.recording
        sorting = self.sorting_analyzer.sorting
        unit_ids = sorting.unit_ids

        # retrieve spike vector and the sampling
        some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()
        self.data["used_spikes"] = some_spikes

        if self.format == "binary_folder":
            # in that case waveforms are extacted directly in files
            np.save(self._get_binary_extension_folder() / "used_spikes.npy", some_spikes)
            file_path = self._get_binary_extension_folder() / "waveforms.npy"
            mode = "memmap"
            copy = False
        else:
            file_path = None
            mode = "shared_memory"
            copy = True

        if self.sparsity is None:
            sparsity_mask = None
        else:
            sparsity_mask = self.sparsity.mask

        all_waveforms = extract_waveforms_to_single_buffer(
            recording,
            some_spikes,
            unit_ids,
            self.nbefore,
            self.nafter,
            mode=mode,
            return_scaled=self.sorting_analyzer.return_scaled,
            file_path=file_path,
            dtype=self.params["dtype"],
            sparsity_mask=sparsity_mask,
            copy=copy,
            job_name="compute_waveforms",
            verbose=verbose,
            **job_kwargs,
        )

        self.data["waveforms"] = all_waveforms

    def _set_params(
        self,
        ms_before: float = 1.0,
        ms_after: float = 2.0,
        dtype=None,
    ):
        recording = self.sorting_analyzer.recording
        if dtype is None:
            dtype = recording.get_dtype()

        if np.issubdtype(dtype, np.integer) and self.sorting_analyzer.return_scaled:
            dtype = "float32"

        dtype = np.dtype(dtype)

        params = dict(
            ms_before=float(ms_before),
            ms_after=float(ms_after),
            dtype=dtype.str,
        )
        return params

    def _select_extension_data(self, unit_ids):
        # random_spikes_indices = self.sorting_analyzer.get_extension("random_spikes").get_data()
        some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()

        keep_unit_indices = np.flatnonzero(np.isin(self.sorting_analyzer.unit_ids, unit_ids))
        spikes = self.sorting_analyzer.sorting.to_spike_vector()
        # some_spikes = spikes[random_spikes_indices]
        keep_spike_mask = np.isin(some_spikes["unit_index"], keep_unit_indices)

        new_data = dict()
        new_data["waveforms"] = self.data["waveforms"][keep_spike_mask, :, :]
        new_data["used_spikes"] = some_spikes[keep_spike_mask]

        return new_data

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask=None, verbose=False, **job_kwargs
    ):
        ##TODO: should be modified since 'used_spikes' is added, but not to be used now
        new_data = dict()

        waveforms = self.data["waveforms"]
        some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()
        if keep_mask is not None:
            spike_indices = self.sorting_analyzer.get_extension("random_spikes").get_data()
            valid = keep_mask[spike_indices]
            some_spikes = some_spikes[valid]
            waveforms = waveforms[valid]
        else:
            waveforms = waveforms.copy()

        old_sparsity = self.sorting_analyzer.sparsity
        if old_sparsity is not None:
            # we need a realignement inside each group because we take the channel intersection sparsity
            for group_ids in merge_unit_groups:
                group_indices = self.sorting_analyzer.sorting.ids_to_indices(group_ids)
                group_sparsity_mask = old_sparsity.mask[group_indices, :]
                group_selection = []
                for unit_id in group_ids:
                    unit_index = self.sorting_analyzer.sorting.id_to_index(unit_id)
                    selection = np.flatnonzero(some_spikes["unit_index"] == unit_index)
                    group_selection.append(selection)
                _inplace_sparse_realign_waveforms(waveforms, group_selection, group_sparsity_mask)

            old_num_chans = int(np.max(np.sum(old_sparsity.mask, axis=1)))
            new_num_chans = int(np.max(np.sum(new_sorting_analyzer.sparsity.mask, axis=1)))
            if new_num_chans < old_num_chans:
                waveforms = waveforms[:, :, :new_num_chans]

        return dict(waveforms=waveforms)

    def get_waveforms_one_unit(self, unit_id, force_dense: bool = False):
        """
        Returns the waveforms of a unit id.

        Parameters
        ----------
        unit_id : int or str
            The unit id to return waveforms for
        force_dense : bool, default: False
            If True, and SortingAnalyzer must be sparse then only waveforms on sparse channels are returned.

        Returns
        -------
        waveforms: np.array
            The waveforms (num_waveforms, num_samples, num_channels).
            In case sparsity is used, only the waveforms on sparse channels are returned.
        """
        sorting = self.sorting_analyzer.sorting
        unit_index = sorting.id_to_index(unit_id)

        waveforms = self.data["waveforms"]
        some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()

        spike_mask = some_spikes["unit_index"] == unit_index
        wfs = waveforms[spike_mask, :, :]

        if self.sorting_analyzer.sparsity is not None:
            chan_inds = self.sorting_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
            wfs = wfs[:, :, : chan_inds.size]
            if force_dense:
                num_channels = self.sorting_analyzer.get_num_channels()
                dense_wfs = np.zeros((wfs.shape[0], wfs.shape[1], num_channels), dtype=wfs.dtype)
                dense_wfs[:, :, chan_inds] = wfs
                wfs = dense_wfs

        return wfs

    def _get_data(self):
        return self.data["waveforms"]
    
    def load_data(self):
        super().load_data()
        if self.format == "binary_folder":
            spike_file = self._get_binary_extension_folder() / "used_spikes.npy"
            if spike_file.exists():
                self.data["used_spikes"] = np.load(spike_file)
            else:
                self.data["used_spikes"] = None 
        elif self.format == "zarr":
            zarr_group = self._get_zarr_extension_group(mode='r')
            if "used_spikes" in zarr_group:
                self.data["used_spikes"] = zarr_group["used_spikes"][:]
            else:
                self.data["used_spikes"] = None

    
def _inplace_sparse_realign_waveforms(waveforms, group_selection, group_sparsity_mask):
    # this is used by "waveforms" extension but also "pca"

    # common mask is intersection
    common_mask = np.all(group_sparsity_mask, axis=0)

    for i in range(len(group_selection)):
        chan_mask = group_sparsity_mask[i, :]
        sel = group_selection[i]
        wfs = waveforms[sel, :, :][:, :, : np.sum(chan_mask)]
        keep_mask = common_mask[chan_mask]
        wfs = wfs[:, :, keep_mask]
        waveforms[:, :, : wfs.shape[2]][sel, :, :] = wfs
        waveforms[:, :, wfs.shape[2] :][sel, :, :] = 0.0


compute_waveforms = ComputeWaveforms.function_factory()
register_result_extension(ComputeWaveforms)



class ComputeDesignatedWaveforms(AnalyzerExtension):
    """
    AnalyzerExtension that extracts waveforms for designated spikes.
    It relies on the 'user_specified_spikes' extension to obtain the
    list of spikes for which to extract waveforms.
    This class is structurally very similar to ComputeWaveforms.
    """
    extension_name = "designated_waveforms"
    depend_on = ["user_specified_spikes"] 
    need_recording = True
    use_nodepipeline = False 
    need_job_kwargs = True   

    @property
    def nbefore(self) -> int:
        return int(self.params["ms_before"] * self.sorting_analyzer.sampling_frequency / 1000.0)

    @property
    def nafter(self) -> int:
        return int(self.params["ms_after"] * self.sorting_analyzer.sampling_frequency / 1000.0)

    def _set_params(
        self,
        ms_before: float = 1.0,
        ms_after: float = 2.0,
        dtype=None,
    ):
        recording = self.sorting_analyzer.recording
        if dtype is None:
            dtype = recording.get_dtype()

        if np.issubdtype(dtype, np.integer) and self.sorting_analyzer.return_scaled:
            dtype = "float32"

        dtype = np.dtype(dtype)

        params = dict(
            ms_before=float(ms_before),
            ms_after=float(ms_after),
            dtype=dtype.str,
        )
        return params

    def _run(self, verbose: bool = False, **job_kwargs): 
        self.data.clear()

        recording = self.sorting_analyzer.recording
        sorting = self.sorting_analyzer.sorting
        unit_ids = sorting.unit_ids

        user_specified_spikes_extension = self.sorting_analyzer.get_extension("user_specified_spikes")
        if user_specified_spikes_extension is None:
            raise RuntimeError("Dependency 'user_specified_spikes' extension not found. "
                               "Please ensure it has been computed or passed correctly.")
        
        some_spikes = user_specified_spikes_extension.get_specified_spikes()
        
        self.data["used_spikes"] = some_spikes

        default_spike_dtype = np.dtype([('sample_index', 'int64'), ('unit_index', 'int64'), ('segment_index', 'int64')])
        try:
            waveforms_dtype_param = np.dtype(self.params["dtype"])
        except TypeError: 
            waveforms_dtype_param = recording.get_dtype() if recording else default_spike_dtype # Fallback if recording is None (should not happen if need_recording=True)


        if some_spikes.size == 0:
            if verbose:
                print(f"Extension {self.extension_name}: No spikes provided by 'user_specified_spikes' "
                      f"extension. Waveform array will be empty.")
            num_channels_for_empty_wfs = recording.get_num_channels() if recording.get_num_channels() > 0 else 1
            waveforms_shape_samples = self.nbefore + self.nafter
            all_waveforms = np.array([], dtype=waveforms_dtype_param).reshape(0, waveforms_shape_samples, num_channels_for_empty_wfs)
        else:
            if self.format == "binary_folder":
                folder = self._get_binary_extension_folder()
                folder.mkdir(exist_ok=True, parents=True) 
                np.save(folder / "used_spikes.npy", self.data["used_spikes"])
                file_path = folder / "waveforms.npy"
                mode = "memmap"
                copy = False 
            elif self.format == "zarr":
                if verbose: print(f"Extension {self.extension_name}: Zarr format selected, using shared_memory as fallback for extract_waveforms.")
                file_path = None; mode = "shared_memory"; copy = True
            else: 
                file_path = None; mode = "shared_memory"; copy = True
            
            sparsity_mask = self.sparsity.mask if self.sparsity is not None else None

            all_waveforms = extract_waveforms_to_single_buffer(
                recording=recording,
                spikes=some_spikes,
                unit_ids=unit_ids, 
                nbefore=self.nbefore,
                nafter=self.nafter,
                mode=mode,
                return_scaled=self.sorting_analyzer.return_scaled,
                file_path=file_path, 
                dtype=waveforms_dtype_param, 
                sparsity_mask=sparsity_mask,
                copy=copy, 
                job_name="compute_designated_waveforms",
                verbose=verbose,
                **job_kwargs, 
            )
        
        self.data["waveforms"] = all_waveforms
        if verbose:
            print(f"Extension {self.extension_name}: Waveform extraction complete. "
                  f"Extracted {some_spikes.size} waveforms.")

    def _select_extension_data(self, unit_ids):
        # random_spikes_indices = self.sorting_analyzer.get_extension("random_spikes").get_data()
        # some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()
        some_spikes = self.sorting_analyzer.get_extension("user_specified_spikes").get_specified_spikes()

        keep_unit_indices = np.flatnonzero(np.isin(self.sorting_analyzer.unit_ids, unit_ids))
        spikes = self.sorting_analyzer.sorting.to_spike_vector()
        # some_spikes = spikes[random_spikes_indices]
        keep_spike_mask = np.isin(some_spikes["unit_index"], keep_unit_indices)

        new_data = dict()
        new_data["waveforms"] = self.data["waveforms"][keep_spike_mask, :, :]
        new_data["used_spikes"] = some_spikes[keep_spike_mask]

        return new_data

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask=None, verbose=False, **job_kwargs
    ):
        ##TODO: should be modified since 'used_spikes' is added, but not to be used now
        new_data = dict()

        waveforms = self.data["waveforms"]
        # some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()
        some_spikes = self.sorting_analyzer.get_extension("user_specified_spikes").get_specified_spikes()
        if keep_mask is not None:
            # spike_indices = self.sorting_analyzer.get_extension("random_spikes").get_data()
            spike_indices = self.sorting_analyzer.get_extension("user_specified_spikes").get_indices()
            valid = keep_mask[spike_indices]
            some_spikes = some_spikes[valid]
            waveforms = waveforms[valid]
        else:
            waveforms = waveforms.copy()

        old_sparsity = self.sorting_analyzer.sparsity
        if old_sparsity is not None:
            # we need a realignement inside each group because we take the channel intersection sparsity
            for group_ids in merge_unit_groups:
                group_indices = self.sorting_analyzer.sorting.ids_to_indices(group_ids)
                group_sparsity_mask = old_sparsity.mask[group_indices, :]
                group_selection = []
                for unit_id in group_ids:
                    unit_index = self.sorting_analyzer.sorting.id_to_index(unit_id)
                    selection = np.flatnonzero(some_spikes["unit_index"] == unit_index)
                    group_selection.append(selection)
                _inplace_sparse_realign_waveforms(waveforms, group_selection, group_sparsity_mask)

            old_num_chans = int(np.max(np.sum(old_sparsity.mask, axis=1)))
            new_num_chans = int(np.max(np.sum(new_sorting_analyzer.sparsity.mask, axis=1)))
            if new_num_chans < old_num_chans:
                waveforms = waveforms[:, :, :new_num_chans]

        return dict(waveforms=waveforms)

    def get_waveforms_one_unit(self, unit_id, force_dense: bool = False):
        """
        Returns the waveforms of a unit id.

        Parameters
        ----------
        unit_id : int or str
            The unit id to return waveforms for
        force_dense : bool, default: False
            If True, and SortingAnalyzer must be sparse then only waveforms on sparse channels are returned.

        Returns
        -------
        waveforms: np.array
            The waveforms (num_waveforms, num_samples, num_channels).
            In case sparsity is used, only the waveforms on sparse channels are returned.
        """
        sorting = self.sorting_analyzer.sorting
        unit_index = sorting.id_to_index(unit_id)

        waveforms = self.data["waveforms"]
        # some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()
        some_spikes = self.sorting_analyzer.get_extension("user_specified_spikes").get_specified_spikes()

        spike_mask = some_spikes["unit_index"] == unit_index
        wfs = waveforms[spike_mask, :, :]

        if self.sorting_analyzer.sparsity is not None:
            chan_inds = self.sorting_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
            wfs = wfs[:, :, : chan_inds.size]
            if force_dense:
                num_channels = self.sorting_analyzer.get_num_channels()
                dense_wfs = np.zeros((wfs.shape[0], wfs.shape[1], num_channels), dtype=wfs.dtype)
                dense_wfs[:, :, chan_inds] = wfs
                wfs = dense_wfs

        return wfs

    def _get_data(self):
        return self.data["waveforms"]
    
    def load_data(self):
        super().load_data()
        if self.format == "binary_folder":
            spike_file = self._get_binary_extension_folder() / "used_spikes.npy"
            if spike_file.exists():
                self.data["used_spikes"] = np.load(spike_file)
            else:
                self.data["used_spikes"] = None 
        elif self.format == "zarr":
            zarr_group = self._get_zarr_extension_group(mode='r')
            if "used_spikes" in zarr_group:
                self.data["used_spikes"] = zarr_group["used_spikes"][:]
            else:
                self.data["used_spikes"] = None


compute_designated_waveforms = ComputeDesignatedWaveforms.function_factory()
register_result_extension(ComputeDesignatedWaveforms)


# class ComputeDesignatedWaveforms(AnalyzerExtension):
#     """
#     AnalyzerExtension that extracts waveforms for designated spike indices (instead of random spikes).

#     Parameters
#     ----------
#     ms_before : float, default: 1.0
#         The number of ms to extract before the spike events
#     ms_after : float, default: 2.0
#         The number of ms to extract after the spike events
#     dtype : None | dtype, default: None
#         The dtype of the waveforms. If None, the dtype of the recording is used.
#     designated_spikes : dict
#         Dictionary mapping unit_id to array of spike indices/frames to extract
#         Example: {"unit1": np.array([120, 305, 418]), "unit2": np.array([500, 600])}
#     """

#     extension_name = "designated_waveforms"
#     depend_on = [] 
#     need_recording = True
#     use_nodepipeline = False
#     need_job_kwargs = True

#     @property
#     def nbefore(self):
#         return int(self.params["ms_before"] * self.sorting_analyzer.sampling_frequency / 1000.0)

#     @property
#     def nafter(self):
#         return int(self.params["ms_after"] * self.sorting_analyzer.sampling_frequency / 1000.0)

#     # def _run(self, verbose=False, **job_kwargs):
#     #     self.data.clear()

#     #     recording = self.sorting_analyzer.recording
#     #     sorting = self.sorting_analyzer.sorting
#     #     unit_ids = sorting.unit_ids

#     #     designated_spikes = self.params["designated_spikes"]

#     #     spike_list = []
#     #     for unit_id in unit_ids:
#     #         if unit_id in designated_spikes:
#     #             frames = designated_spikes[unit_id]
#     #             unit_index = sorting.id_to_index(unit_id)
#     #             spike_list.append(np.array(
#     #                 [(frame, unit_index, 0) for frame in frames],  # segment_index设为0
#     #                 dtype=[('sample_index', 'int64'), ('unit_index', 'int64'), ('segment_index', 'int64')]
#     #             ))
        
#     #     if len(spike_list) == 0:
#     #         raise ValueError("No designated spikes provided for any unit")
        
#     #     some_spikes = np.concatenate(spike_list)
#     #     some_spikes.sort(order='sample_index')  # 按时间排序
#     #     self.data["designated_spikes"] = some_spikes  # 保存使用的spike信息
#     #     self.data["used_spikes"] = some_spikes  # 保存使用的spike信息

#     #     if self.format == "binary_folder":
#     #         np.save(self._get_binary_extension_folder() / "used_spikes.npy", some_spikes)
#     #         file_path = self._get_binary_extension_folder() / "waveforms.npy"
#     #         mode = "memmap"
#     #         copy = False
#     #     else:
#     #         file_path = None
#     #         mode = "shared_memory"
#     #         copy = True

#     #     sparsity_mask = self.sparsity.mask if self.sparsity is not None else None

#     #     all_waveforms = extract_waveforms_to_single_buffer(
#     #         recording,
#     #         some_spikes,
#     #         unit_ids,
#     #         self.nbefore,
#     #         self.nafter,
#     #         mode=mode,
#     #         return_scaled=self.sorting_analyzer.return_scaled,
#     #         file_path=file_path,
#     #         dtype=self.params["dtype"],
#     #         sparsity_mask=sparsity_mask,
#     #         copy=copy,
#     #         job_name="compute_designated_waveforms",
#     #         verbose=verbose,
#     #         **job_kwargs,
#     #     )

#     #     self.data["waveforms"] = all_waveforms
#     #     # self.data["designated_spikes"] = some_spikes  # 保存使用的spike信息


#     # def _set_params(
#     #     self,
#     #     ms_before: float = 1.0,
#     #     ms_after: float = 2.0,
#     #     dtype=None,
#     #     designated_spikes=None ###
#     # ):
#     #     recording = self.sorting_analyzer.recording
#     #     if dtype is None:
#     #         dtype = recording.get_dtype()

#     #     if np.issubdtype(dtype, np.integer) and self.sorting_analyzer.return_scaled:
#     #         dtype = "float32"

#     #     dtype = np.dtype(dtype)

#     #     if designated_spikes is None:
#     #         designated_spikes = {}

#     #     params = dict(
#     #         ms_before=float(ms_before),
#     #         ms_after=float(ms_after),
#     #         dtype=dtype.str,
#     #         designated_spikes=designated_spikes  #
#     #     )
#     #     return params
#     def _set_params(self,
#                     ms_before: float = 1.0,
#                     ms_after: float = 2.0,
#                     dtype=None,
#                     selected_global_indices: np.ndarray = None # 修改后的参数
#                    ):
#         """
#         Set parameters for waveform extraction from designated global spike indices.

#         Parameters
#         ----------
#         ms_before : float, default: 1.0
#             Time in ms before the spike event.
#         ms_after : float, default: 2.0
#             Time in ms after the spike event.
#         dtype : None or np.dtype, default: None
#             The dtype of the extracted waveforms. If None, uses recording dtype.
#         selected_global_indices : np.ndarray or None
#             A 1D array of global spike indices (row numbers into sorting.to_spike_vector())
#             for which to extract waveforms. If None or empty, no waveforms are extracted.
#         """
#         recording = self.sorting_analyzer.recording
#         final_dtype = np.dtype(dtype) if dtype is not None else recording.get_dtype()

#         if np.issubdtype(final_dtype, np.integer) and self.sorting_analyzer.return_scaled:
#             final_dtype = np.dtype("float32")
        
#         if selected_global_indices is None:
#             # Allowing None to mean "no spikes designated", will result in empty extraction
#             selected_global_indices_arr = np.array([], dtype=int)
#             print(f"Extension {self.extension_name}: 'selected_global_indices' is None, will result in empty waveforms.")
#         elif not isinstance(selected_global_indices, np.ndarray) or selected_global_indices.ndim != 1:
#             try:
#                 selected_global_indices_arr = np.asarray(selected_global_indices, dtype=int).flatten()
#                 print(f"Extension {self.extension_name}: 'selected_global_indices' was converted to a 1D int array.")
#             except ValueError: # pragma: no cover
#                 raise ValueError("`selected_global_indices` must be a 1D numpy array or convertible to one containing integers.")
#         else:
#             selected_global_indices_arr = selected_global_indices
        
#         if not np.issubdtype(selected_global_indices_arr.dtype, np.integer):
#             try:
#                 selected_global_indices_arr = selected_global_indices_arr.astype(int)
#             except ValueError: # pragma: no cover
#                  raise ValueError("`selected_global_indices` must contain integer-like values.")


#         params = dict(
#             ms_before=float(ms_before),
#             ms_after=float(ms_after),
#             dtype=final_dtype.str,  # Store dtype as string
#             selected_global_indices=selected_global_indices_arr # Store the validated array
#         )
#         return params

#     def _run(self, verbose=False, **job_kwargs):
#         self.data.clear() # Clear previous data

#         recording = self.sorting_analyzer.recording
#         sorting = self.sorting_analyzer.sorting
#         unit_ids_in_sorting = sorting.unit_ids # All unit_ids in the current sorting object

#         # Retrieve the pre-validated global spike indices from parameters
#         final_global_indices_to_extract = self.params["selected_global_indices"]

#         # Prepare default empty spike vector dtype (robustly)
#         default_spike_dtype = np.dtype([('sample_index', 'int64'), ('unit_index', 'int64'), ('segment_index', 'int64')])
#         try:
#             if sorting.get_total_num_spikes() > 0:
#                 # Attempt to get the exact dtype from the sorting object's spike vector
#                 # Getting just one spike (if any) to infer dtype is safer than loading all if not needed yet.
#                 _idx_for_dtype = np.array([0], dtype=int) if sorting.get_total_num_spikes() > 0 else None
#                 spike_vector_dtype = sorting.to_spike_vector(indices=_idx_for_dtype).dtype
#             else: # Sorting object is empty
#                 spike_vector_dtype = default_spike_dtype
#         except Exception: # Fallback in case of any issues
#             spike_vector_dtype = default_spike_dtype


#         if final_global_indices_to_extract is None or final_global_indices_to_extract.size == 0:
#             if verbose:
#                 print(f"Extension {self.extension_name}: No 'selected_global_indices' to process. "
#                       f"Waveform array will be empty.")
#             # Create empty outputs that match expected structure
#             some_spikes = np.array([], dtype=spike_vector_dtype)
#             # Determine num_channels for empty waveform array shape, default to 1 if no recording channels
#             num_channels_for_empty_wfs = recording.get_num_channels() if recording.get_num_channels() > 0 else 1
#             all_waveforms = np.array([], dtype=np.dtype(self.params["dtype"])).reshape(0, self.nbefore + self.nafter, num_channels_for_empty_wfs)
#         else:
#             # Get the full spike vector from the analyzer's sorting object
#             full_spike_vector = sorting.to_spike_vector(concatenated=True)

#             if full_spike_vector.size == 0 and final_global_indices_to_extract.size > 0:
#                  if verbose:
#                     print(f"Extension {self.extension_name}: 'selected_global_indices' were provided, "
#                           f"but the sorting object '{sorting}' is empty. No waveforms extracted.")
#                  some_spikes = np.array([], dtype=spike_vector_dtype)
#                  num_channels_for_empty_wfs = recording.get_num_channels() if recording.get_num_channels() > 0 else 1
#                  all_waveforms = np.array([], dtype=np.dtype(self.params["dtype"])).reshape(0, self.nbefore + self.nafter, num_channels_for_empty_wfs)
#             else:
#                 # Validate indices against the size of the full_spike_vector
#                 # Indices must be non-negative and less than the size of the vector
#                 valid_mask = (final_global_indices_to_extract >= 0) & (final_global_indices_to_extract < full_spike_vector.size)
#                 valid_indices = final_global_indices_to_extract[valid_mask]

#                 if verbose and np.sum(~valid_mask) > 0:
#                     print(f"Extension {self.extension_name}: {np.sum(~valid_mask)} provided global indices "
#                           f"were out of bounds (0 to {full_spike_vector.size -1}) and were ignored.")
                
#                 if valid_indices.size == 0:
#                     if verbose:
#                         print(f"Extension {self.extension_name}: All provided indices were out of bounds or array became empty "
#                               f"after validation. No waveforms will be extracted.")
#                     some_spikes = np.array([], dtype=spike_vector_dtype)
#                     num_channels_for_empty_wfs = recording.get_num_channels() if recording.get_num_channels() > 0 else 1
#                     all_waveforms = np.array([], dtype=np.dtype(self.params["dtype"])).reshape(0, self.nbefore + self.nafter, num_channels_for_empty_wfs)
#                 else:
#                     # Select the actual spike events using these validated global indices
#                     some_spikes = full_spike_vector[valid_indices]
                    
#                     # Determine file path and mode for waveform storage
#                     if self.format == "binary_folder":
#                         folder = self._get_binary_extension_folder()
#                         folder.mkdir(exist_ok=True, parents=True)
#                         np.save(folder / "used_spikes.npy", some_spikes)
#                         file_path = folder / "waveforms.npy"
#                         mode = "memmap"
#                         copy = False
#                     elif self.format == "zarr":
#                         # Requires specific zarr handling, for now use shared_memory logic as placeholder
#                         # zarr_group = self._get_zarr_extension_group(mode='w')
#                         # if "used_spikes" in zarr_group: del zarr_group["used_spikes"]
#                         # zarr_group.array("used_spikes", data=some_spikes, chunks=None)
#                         # file_path = self._get_zarr_root_path() # Path to zarr root, specific handling in extract
#                         # mode = "zarr" # Mode for extract_waveforms_to_single_buffer
#                         # copy = False # Zarr handles its own writing
#                         # Simplified for now:
#                         file_path = None
#                         mode = "shared_memory"
#                         copy = True
#                     else: # Default to shared memory if format is 'memory' or other
#                         file_path = None
#                         mode = "shared_memory"
#                         copy = True
                    
#                     sparsity_mask_to_use = self.sparsity.mask if self.sparsity is not None else None

#                     all_waveforms = extract_waveforms_to_single_buffer(
#                         recording=recording,
#                         spikes=some_spikes,
#                         unit_ids=unit_ids_in_sorting, # Pass all unit_ids from sorting for consistent sparsity
#                         nbefore=self.nbefore,
#                         nafter=self.nafter,
#                         mode=mode,
#                         return_scaled=self.sorting_analyzer.return_scaled,
#                         file_path=file_path, # For "memmap" or "zarr"
#                         dtype=np.dtype(self.params["dtype"]), # Ensure it's a numpy dtype object
#                         sparsity_mask=sparsity_mask_to_use,
#                         copy=copy, # Important for shared_memory vs memmap/zarr
#                         job_name=f"compute_{self.extension_name}",
#                         verbose=verbose,
#                         **job_kwargs,
#                     )

#         # Store results
#         self.data["waveforms"] = all_waveforms
#         self.data["used_spikes"] = some_spikes # Store the structured array of spikes used

#         if verbose:
#             print(f"Extension {self.extension_name}: Waveform extraction complete. "
#                   f"Extracted {some_spikes.size} waveforms.")

#     def _select_extension_data(self, unit_ids):
#         # some_spikes = self.data["designated_spikes"]
#         some_spikes = self.data["used_spikes"]
        
#         keep_unit_indices = np.flatnonzero(np.isin(self.sorting_analyzer.unit_ids, unit_ids))
#         keep_spike_mask = np.isin(some_spikes["unit_index"], keep_unit_indices)

#         new_data = dict()
#         new_data["waveforms"] = self.data["waveforms"][keep_spike_mask, :, :]
#         # new_data["designated_spikes"] = some_spikes[keep_spike_mask]
#         new_data["used_spikes"] = some_spikes[keep_spike_mask]

#         return new_data

#     # def get_waveforms_one_unit(self, unit_id, force_dense: bool = False):
#     #     """
#     #     Returns the waveforms of a specified unit.
#     #     """
#     #     sorting = self.sorting_analyzer.sorting
#     #     unit_index = sorting.id_to_index(unit_id)

#     #     waveforms = self.data["waveforms"]
#     #     # some_spikes = self.data["designated_spikes"]
#     #     some_spikes = self.data["used_spikes"]

#     #     spike_mask = some_spikes["unit_index"] == unit_index
#     #     wfs = waveforms[spike_mask, :, :]

#     #     if self.sorting_analyzer.sparsity is not None:
#     #         chan_inds = self.sorting_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
#     #         wfs = wfs[:, :, : chan_inds.size]
#     #         if force_dense:
#     #             num_channels = self.sorting_analyzer.get_num_channels()
#     #             dense_wfs = np.zeros((wfs.shape[0], wfs.shape[1], num_channels), dtype=wfs.dtype)
#     #             dense_wfs[:, :, chan_inds] = wfs
#     #             wfs = dense_wfs

#     #     return wfs

#     # def _get_data(self):
#     #     return {
#     #         "waveforms": self.data["waveforms"],
#     #         # "used_spikes": self.data["designated_spikes"]
#     #         "used_spikes": self.data["used_spikes"],  # 返回使用的spike信息
#     #     }
    
#     # def load_data(self):
#     #     super().load_data()  
#     #     if self.format == "binary_folder":
#     #         spike_file = self._get_binary_extension_folder() / "used_spikes.npy"
#     #         if spike_file.exists():
#     #             self.data["used_spikes"] = np.load(spike_file)
#     #     elif self.format == "zarr":
#     #         zarr_group = self._get_zarr_extension_group(mode='r')
#     #         if "used_spikes" in zarr_group:
#     #             self.data["used_spikes"] = zarr_group["used_spikes"][:]


#     def get_waveforms_one_unit(self, unit_id, force_dense: bool = False):
#         # This method's logic should be very similar to the one in ComputeWaveforms,
#         # as self.data["used_spikes"] and self.data["waveforms"] are now consistently formatted.
        
#         # Ensure data is loaded if extension was loaded from disk/zarr
#         if not self.data: # Or a more specific check if 'waveforms' or 'used_spikes' are missing
#             self.load_data()

#         if "waveforms" not in self.data or "used_spikes" not in self.data:
#              # This might happen if _run resulted in empty extraction and didn't populate them,
#              # or if data loading failed.
#             print(f"Warning: Waveform data or used_spikes not found for extension {self.extension_name}. Returning None.")
#             return None

#         waveforms_all_selected = self.data["waveforms"]
#         used_spikes_all_selected = self.data["used_spikes"]

#         if waveforms_all_selected.shape[0] == 0 or used_spikes_all_selected.size == 0:
#             # No waveforms were extracted at all
#             return np.array([], dtype=waveforms_all_selected.dtype).reshape(0, waveforms_all_selected.shape[1], waveforms_all_selected.shape[2])


#         sorting = self.sorting_analyzer.sorting
#         try:
#             unit_index_internal = sorting.id_to_index(unit_id)
#         except ValueError: # unit_id not found in sorting
#             print(f"Warning: Unit ID {unit_id} not found in the current sorting object. Returning None.")
#             return None


#         # Find which of the "used_spikes" belong to the requested unit_id
#         spike_mask_for_unit = used_spikes_all_selected["unit_index"] == unit_index_internal
        
#         wfs_unit = waveforms_all_selected[spike_mask_for_unit]

#         if wfs_unit.shape[0] == 0: # No spikes for this specific unit among the selected ones
#             return wfs_unit # Return empty array with correct dimensions

#         # Handle sparsity and force_dense (standard logic)
#         if self.sorting_analyzer.sparsity is not None and not force_dense:
#             # Waveforms are already sparse as per sparsity_mask during extraction,
#             # but stored in a potentially padded array (max sparse channels).
#             # We need to select the actual channels for this unit.
#             chan_inds_sparse = self.sorting_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
#             # The third dimension of wfs_unit might be max_sparse_channels or total_channels
#             # if sparsity_mask was None. If sparsity_mask was used, it's max_sparse_channels.
#             # The `extract_waveforms_to_single_buffer` packs sparse channels at the beginning.
#             wfs_unit = wfs_unit[:, :, :chan_inds_sparse.size]
#         elif self.sorting_analyzer.sparsity is not None and force_dense:
#             chan_inds_sparse = self.sorting_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
#             # wfs_unit currently has shape (n_spikes, n_samples, n_sparse_chans_for_this_unit)
#             # if it was extracted sparsely and sliced by chan_inds_sparse.size previously.
#             # Or, if it wasn't sliced yet, its third dim is max_sparse_channels.
#             # Let's assume wfs_unit has been appropriately prepared by extract_waveforms_to_single_buffer,
#             # meaning its third dim is max_sparse_chans and data for this unit is in the first chan_inds_sparse.size channels.
            
#             current_wfs_sparse_channels = wfs_unit[:, :, :chan_inds_sparse.size]

#             num_total_channels = self.sorting_analyzer.get_num_channels()
#             dense_wfs = np.zeros((current_wfs_sparse_channels.shape[0], current_wfs_sparse_channels.shape[1], num_total_channels), dtype=current_wfs_sparse_channels.dtype)
#             dense_wfs[:, :, chan_inds_sparse] = current_wfs_sparse_channels
#             wfs_unit = dense_wfs
#         # If no sparsity, wfs_unit is already dense with all channels.

#         return wfs_unit
        
#     def load_data(self): # Ensure this is consistent
#         super().load_data() # Call base class load_data if it exists or handles general loading
#         # Load "used_spikes" if format is binary_folder or zarr
#         if self.format == "binary_folder":
#             folder = self._get_binary_extension_folder()
#             spike_file = folder / "used_spikes.npy"
#             if spike_file.exists():
#                 self.data["used_spikes"] = np.load(spike_file)
#             elif "waveforms" in self.data and self.data["waveforms"].size > 0 : # Waveforms exist but no used_spikes file
#                  print(f"Warning: 'used_spikes.npy' not found in {folder} for {self.extension_name}, "
#                        "but waveforms data is present. 'used_spikes' might be missing or data is inconsistent.")
#                  # Attempt to create an empty placeholder if not essential for all ops, or raise error
#                  # self.data["used_spikes"] = np.array([], dtype=default_spike_dtype_from_above)


#         elif self.format == "zarr":
#             # This would be something like:
#             # zarr_group = self._get_zarr_extension_group(mode='r')
#             # if "used_spikes" in zarr_group:
#             #     self.data["used_spikes"] = zarr_group["used_spikes"][:]
#             # else: ... handle missing ...
#             pass # Placeholder for Zarr loading of used_spikes



# compute_designated_waveforms = ComputeDesignatedWaveforms.function_factory()
# register_result_extension(ComputeDesignatedWaveforms)


class ComputeTemplates(AnalyzerExtension):
    """
    AnalyzerExtension that computes templates (average, std, median, percentile, ...)

    This depends on the "waveforms" extension (`SortingAnalyzer.compute("waveforms")`)

    When the "waveforms" extension is already computed, then the recording is not needed anymore for this extension.

    Note: by default only the average and std are computed. Other operators (std, median, percentile) can be computed on demand
    after the SortingAnalyzer.compute("templates") and then the data dict is updated on demand.

    Parameters
    ----------
    operators: list[str] | list[(str, float)] (for percentile)
        The operators to compute. Can be "average", "std", "median", "percentile"
        If percentile is used, then the second element of the tuple is the percentile to compute.

    Returns
    -------
    templates: np.ndarray
        The computed templates with shape (num_units, num_samples, num_channels)
    """

    extension_name = "templates"
    depend_on = ["random_spikes|waveforms"]
    need_recording = True
    use_nodepipeline = False
    need_job_kwargs = True
    need_backward_compatibility_on_load = True

    def _handle_backward_compatibility_on_load(self):
        if "ms_before" not in self.params:
            # compatibility february 2024 > july 2024
            self.params["ms_before"] = self.params["nbefore"] * 1000.0 / self.sorting_analyzer.sampling_frequency

        if "ms_after" not in self.params:
            # compatibility february 2024 > july 2024
            self.params["ms_after"] = self.params["nafter"] * 1000.0 / self.sorting_analyzer.sampling_frequency

    def _set_params(self, ms_before: float = 1.0, ms_after: float = 2.0, operators=None):
        operators = operators or ["average", "std"]
        assert isinstance(operators, list)
        for operator in operators:
            if isinstance(operator, str):
                if operator not in ("average", "std", "median", "mad"):
                    error_msg = (
                        f"You have entered an operator {operator} in your `operators` argument which is "
                        f"not supported. Please use any of ['average', 'std', 'median', 'mad'] instead."
                    )
                    raise ValueError(error_msg)
            else:
                assert isinstance(operator, (list, tuple))
                assert len(operator) == 2
                assert operator[0] == "percentile"

        waveforms_extension = self.sorting_analyzer.get_extension("waveforms")
        if waveforms_extension is not None:
            ms_before = waveforms_extension.params["ms_before"]
            ms_after = waveforms_extension.params["ms_after"]

        params = dict(
            operators=operators,
            ms_before=ms_before,
            ms_after=ms_after,
        )
        return params

    def _run(self, verbose=False, **job_kwargs):
        self.data.clear()

        if self.sorting_analyzer.has_extension("waveforms"):
            self._compute_and_append_from_waveforms(self.params["operators"])

        else:
            bad_operator_list = [
                operator for operator in self.params["operators"] if operator not in ("average", "std")
            ]
            if len(bad_operator_list) > 0:
                raise ValueError(
                    f"Computing templates with operators {bad_operator_list} requires the 'waveforms' extension"
                )

            recording = self.sorting_analyzer.recording
            sorting = self.sorting_analyzer.sorting
            unit_ids = sorting.unit_ids

            # retrieve spike vector and the sampling
            some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()

            return_scaled = self.sorting_analyzer.return_scaled

            return_std = "std" in self.params["operators"]
            output = estimate_templates_with_accumulator(
                recording,
                some_spikes,
                unit_ids,
                self.nbefore,
                self.nafter,
                return_scaled=return_scaled,
                return_std=return_std,
                verbose=verbose,
                **job_kwargs,
            )

            # Output of estimate_templates_with_accumulator is either (templates,) or (templates, stds)
            if return_std:
                templates, stds = output
                self.data["average"] = templates
                self.data["std"] = stds
            else:
                self.data["average"] = output

    def _compute_and_append_from_waveforms(self, operators):
        if not self.sorting_analyzer.has_extension("waveforms"):
            raise ValueError(f"Computing templates with operators {operators} requires the 'waveforms' extension")

        unit_ids = self.sorting_analyzer.unit_ids
        channel_ids = self.sorting_analyzer.channel_ids
        waveforms_extension = self.sorting_analyzer.get_extension("waveforms")
        waveforms = waveforms_extension.data["waveforms"]

        num_samples = waveforms.shape[1]

        for operator in operators:
            if isinstance(operator, str) and operator in ("average", "std", "median"):
                key = operator
            elif isinstance(operator, (list, tuple)):
                operator, percentile = operator
                assert operator == "percentile"
                key = f"pencentile_{percentile}"
            else:
                raise ValueError(f"ComputeTemplates: wrong operator {operator}")
            self.data[key] = np.zeros((unit_ids.size, num_samples, channel_ids.size))

        # spikes = self.sorting_analyzer.sorting.to_spike_vector()
        # some_spikes = spikes[self.sorting_analyzer.random_spikes_indices]

        assert self.sorting_analyzer.has_extension(
            "random_spikes"
        ), "compute 'templates' requires the random_spikes extension. You can run sorting_analyzer.compute('random_spikes')"
        some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()
        for unit_index, unit_id in enumerate(unit_ids):
            spike_mask = some_spikes["unit_index"] == unit_index
            wfs = waveforms[spike_mask, :, :]
            if wfs.shape[0] == 0:
                continue

            for operator in operators:
                if operator == "average":
                    arr = np.average(wfs, axis=0)
                    key = operator
                elif operator == "std":
                    arr = np.std(wfs, axis=0)
                    key = operator
                elif operator == "median":
                    arr = np.median(wfs, axis=0)
                    key = operator
                elif isinstance(operator, (list, tuple)):
                    operator, percentile = operator
                    arr = np.percentile(wfs, percentile, axis=0)
                    key = f"pencentile_{percentile}"

                if self.sparsity is None:
                    self.data[key][unit_index, :, :] = arr
                else:
                    channel_indices = self.sparsity.unit_id_to_channel_indices[unit_id]
                    self.data[key][unit_index, :, :][:, channel_indices] = arr[:, : channel_indices.size]

    @property
    def nbefore(self):
        nbefore = int(self.params["ms_before"] * self.sorting_analyzer.sampling_frequency / 1000.0)
        return nbefore

    @property
    def nafter(self):
        nafter = int(self.params["ms_after"] * self.sorting_analyzer.sampling_frequency / 1000.0)
        return nafter

    def _select_extension_data(self, unit_ids):
        keep_unit_indices = np.flatnonzero(np.isin(self.sorting_analyzer.unit_ids, unit_ids))

        new_data = dict()
        for key, arr in self.data.items():
            new_data[key] = arr[keep_unit_indices, :, :]

        return new_data

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask=None, verbose=False, **job_kwargs
    ):

        all_new_units = new_sorting_analyzer.unit_ids
        new_data = dict()
        counts = self.sorting_analyzer.sorting.count_num_spikes_per_unit()
        for key, arr in self.data.items():
            new_data[key] = np.zeros((len(all_new_units), arr.shape[1], arr.shape[2]), dtype=arr.dtype)
            for unit_index, unit_id in enumerate(all_new_units):
                if unit_id not in new_unit_ids:
                    keep_unit_index = self.sorting_analyzer.sorting.id_to_index(unit_id)
                    new_data[key][unit_index] = arr[keep_unit_index, :, :]
                else:
                    merge_group = merge_unit_groups[list(new_unit_ids).index(unit_id)]
                    keep_unit_indices = self.sorting_analyzer.sorting.ids_to_indices(merge_group)
                    # We do a weighted sum of the templates
                    weights = np.zeros(len(merge_group), dtype=np.float32)
                    for count, merge_unit_id in enumerate(merge_group):
                        weights[count] = counts[merge_unit_id]
                    weights /= weights.sum()
                    new_data[key][unit_index] = (arr[keep_unit_indices, :, :] * weights[:, np.newaxis, np.newaxis]).sum(
                        0
                    )
                    if new_sorting_analyzer.sparsity is not None:
                        chan_ids = new_sorting_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
                        mask = ~np.isin(np.arange(arr.shape[2]), chan_ids)
                        new_data[key][unit_index][:, mask] = 0

        return new_data

    def _get_data(self, operator="average", percentile=None, outputs="numpy"):
        if operator != "percentile":
            key = operator
        else:
            assert percentile is not None, "You must provide percentile=... if `operator=percentile`"
            key = f"percentile_{percentile}"

        if key not in self.data.keys():
            error_msg = (
                f"You have entered `operator={key}`, but the only operators calculated are "
                f"{list(self.data.keys())}. Please use one of these as your `operator` in the "
                f"`get_data` function."
            )
            raise ValueError(error_msg)

        templates_array = self.data[key]

        if outputs == "numpy":
            return templates_array
        elif outputs == "Templates":
            return Templates(
                templates_array=templates_array,
                sampling_frequency=self.sorting_analyzer.sampling_frequency,
                nbefore=self.nbefore,
                channel_ids=self.sorting_analyzer.channel_ids,
                unit_ids=self.sorting_analyzer.unit_ids,
                probe=self.sorting_analyzer.get_probe(),
            )
        else:
            raise ValueError("outputs must be `numpy` or `Templates`")

    def get_templates(self, unit_ids=None, operator="average", percentile=None, save=True, outputs="numpy"):
        """
        Return templates (average, std, median or percentiles) for multiple units.

        If not computed yet then this is computed on demand and optionally saved.

        Parameters
        ----------
        unit_ids : list or None
            Unit ids to retrieve waveforms for
        operator : "average" | "median" | "std" | "percentile", default: "average"
            The operator to compute the templates
        percentile : float, default: None
            Percentile to use for operator="percentile"
        save : bool, default: True
            In case, the operator is not computed yet it can be saved to folder or zarr
        outputs : "numpy" | "Templates", default: "numpy"
            Whether to return a numpy array or a Templates object

        Returns
        -------
        templates : np.array | Templates
            The returned templates (num_units, num_samples, num_channels)
        """
        if operator != "percentile":
            key = operator
        else:
            assert percentile is not None, "You must provide percentile=... if `operator='percentile'`"
            key = f"pencentile_{percentile}"

        if key in self.data:
            templates_array = self.data[key]
        else:
            if operator != "percentile":
                self._compute_and_append_from_waveforms([operator])
                self.params["operators"] += [operator]
            else:
                self._compute_and_append_from_waveforms([(operator, percentile)])
                self.params["operators"] += [(operator, percentile)]
            templates_array = self.data[key]

            if save:
                if not self.sorting_analyzer.is_read_only():
                    self.save()

        if unit_ids is not None:
            unit_indices = self.sorting_analyzer.sorting.ids_to_indices(unit_ids)
            templates_array = templates_array[unit_indices, :, :]
        else:
            unit_ids = self.sorting_analyzer.unit_ids

        if outputs == "numpy":
            return templates_array
        elif outputs == "Templates":
            return Templates(
                templates_array=templates_array,
                sampling_frequency=self.sorting_analyzer.sampling_frequency,
                nbefore=self.nbefore,
                channel_ids=self.sorting_analyzer.channel_ids,
                unit_ids=unit_ids,
                probe=self.sorting_analyzer.get_probe(),
                is_scaled=self.sorting_analyzer.return_scaled,
            )
        else:
            raise ValueError("`outputs` must be 'numpy' or 'Templates'")

    def get_unit_template(self, unit_id, operator="average"):
        """
        Return template for a single unit.

        Parameters
        ----------
        unit_id: str | int
            Unit id to retrieve waveforms for
        operator: str, default: "average"
             The operator to compute the templates

        Returns
        -------
        template: np.array
            The returned template (num_samples, num_channels)
        """

        templates = self.data[operator]
        unit_index = self.sorting_analyzer.sorting.id_to_index(unit_id)

        return np.array(templates[unit_index, :, :])


compute_templates = ComputeTemplates.function_factory()
register_result_extension(ComputeTemplates)


class ComputeDesignatedTemplates(AnalyzerExtension):
    """
    AnalyzerExtension that computes templates (average, std, median, percentile, ...)

    This depends on the "waveforms" extension (`SortingAnalyzer.compute("waveforms")`)

    When the "waveforms" extension is already computed, then the recording is not needed anymore for this extension.

    Note: by default only the average and std are computed. Other operators (std, median, percentile) can be computed on demand
    after the SortingAnalyzer.compute("templates") and then the data dict is updated on demand.

    Parameters
    ----------
    operators: list[str] | list[(str, float)] (for percentile)
        The operators to compute. Can be "average", "std", "median", "percentile"
        If percentile is used, then the second element of the tuple is the percentile to compute.

    Returns
    -------
    templates: np.ndarray
        The computed templates with shape (num_units, num_samples, num_channels)
    """

    extension_name = "designated_templates"
    depend_on = ["designated_waveforms"]
    need_recording = True
    use_nodepipeline = False
    need_job_kwargs = True
    need_backward_compatibility_on_load = True

    def _handle_backward_compatibility_on_load(self):
        if "ms_before" not in self.params:
            # compatibility february 2024 > july 2024
            self.params["ms_before"] = self.params["nbefore"] * 1000.0 / self.sorting_analyzer.sampling_frequency

        if "ms_after" not in self.params:
            # compatibility february 2024 > july 2024
            self.params["ms_after"] = self.params["nafter"] * 1000.0 / self.sorting_analyzer.sampling_frequency

    def _set_params(self, ms_before: float = 1.0, ms_after: float = 2.0, operators=None):
        operators = operators or ["average", "std"]
        assert isinstance(operators, list)
        for operator in operators:
            if isinstance(operator, str):
                if operator not in ("average", "std", "median", "mad"):
                    error_msg = (
                        f"You have entered an operator {operator} in your `operators` argument which is "
                        f"not supported. Please use any of ['average', 'std', 'median', 'mad'] instead."
                    )
                    raise ValueError(error_msg)
            else:
                assert isinstance(operator, (list, tuple))
                assert len(operator) == 2
                assert operator[0] == "percentile"

        waveforms_extension = self.sorting_analyzer.get_extension("designated_waveforms")
        if waveforms_extension is not None:
            ms_before = waveforms_extension.params["ms_before"]
            ms_after = waveforms_extension.params["ms_after"]

        params = dict(
            operators=operators,
            ms_before=ms_before,
            ms_after=ms_after,
        )
        return params

    def _run(self, verbose=False, **job_kwargs):
        self.data.clear()

        if self.sorting_analyzer.has_extension("designated_waveforms"):
            self._compute_and_append_from_waveforms(self.params["operators"])

        else:
            bad_operator_list = [
                operator for operator in self.params["operators"] if operator not in ("average", "std")
            ]
            if len(bad_operator_list) > 0:
                raise ValueError(
                    f"Computing templates with operators {bad_operator_list} requires the 'waveforms' extension"
                )

            recording = self.sorting_analyzer.recording
            sorting = self.sorting_analyzer.sorting
            unit_ids = sorting.unit_ids

            # retrieve spike vector and the sampling
            # some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes()
            some_spikes = self.sorting_analyzer.get_extension("designated_waveforms").data["used_spikes"]

            return_scaled = self.sorting_analyzer.return_scaled

            return_std = "std" in self.params["operators"]
            output = estimate_templates_with_accumulator(
                recording,
                some_spikes,
                unit_ids,
                self.nbefore,
                self.nafter,
                return_scaled=return_scaled,
                return_std=return_std,
                verbose=verbose,
                **job_kwargs,
            )

            # Output of estimate_templates_with_accumulator is either (templates,) or (templates, stds)
            if return_std:
                templates, stds = output
                self.data["average"] = templates
                self.data["std"] = stds
            else:
                self.data["average"] = output

    def _compute_and_append_from_waveforms(self, operators):
        if not self.sorting_analyzer.has_extension("designated_waveforms"):
            raise ValueError(f"Computing templates with operators {operators} requires the 'waveforms' extension")

        unit_ids = self.sorting_analyzer.unit_ids
        channel_ids = self.sorting_analyzer.channel_ids
        waveforms_extension = self.sorting_analyzer.get_extension("designated_waveforms")
        waveforms = waveforms_extension.data["waveforms"]

        num_samples = waveforms.shape[1]

        for operator in operators:
            if isinstance(operator, str) and operator in ("average", "std", "median"):
                key = operator
            elif isinstance(operator, (list, tuple)):
                operator, percentile = operator
                assert operator == "percentile"
                key = f"pencentile_{percentile}"
            else:
                raise ValueError(f"ComputeTemplates: wrong operator {operator}")
            self.data[key] = np.zeros((unit_ids.size, num_samples, channel_ids.size))

        # spikes = self.sorting_analyzer.sorting.to_spike_vector()
        # some_spikes = spikes[self.sorting_analyzer.random_spikes_indices]

        # assert self.sorting_analyzer.has_extension(
        #     "random_spikes"
        # ), "compute 'templates' requires the random_spikes extension. You can run sorting_analyzer.compute('random_spikes')"
        # some_spikes = self.sorting_analyzer.get_extension("random_spikes").get_random_spikes
        some_spikes = self.sorting_analyzer.get_extension("designated_waveforms").data["used_spikes"]
        for unit_index, unit_id in enumerate(unit_ids):
            spike_mask = some_spikes["unit_index"] == unit_index
            wfs = waveforms[spike_mask, :, :]
            if wfs.shape[0] == 0:
                continue

            for operator in operators:
                if operator == "average":
                    arr = np.average(wfs, axis=0)
                    key = operator
                elif operator == "std":
                    arr = np.std(wfs, axis=0)
                    key = operator
                elif operator == "median":
                    arr = np.median(wfs, axis=0)
                    key = operator
                elif isinstance(operator, (list, tuple)):
                    operator, percentile = operator
                    arr = np.percentile(wfs, percentile, axis=0)
                    key = f"pencentile_{percentile}"

                if self.sparsity is None:
                    self.data[key][unit_index, :, :] = arr
                else:
                    channel_indices = self.sparsity.unit_id_to_channel_indices[unit_id]
                    self.data[key][unit_index, :, :][:, channel_indices] = arr[:, : channel_indices.size]

    @property
    def nbefore(self):
        nbefore = int(self.params["ms_before"] * self.sorting_analyzer.sampling_frequency / 1000.0)
        return nbefore

    @property
    def nafter(self):
        nafter = int(self.params["ms_after"] * self.sorting_analyzer.sampling_frequency / 1000.0)
        return nafter

    def _select_extension_data(self, unit_ids):
        keep_unit_indices = np.flatnonzero(np.isin(self.sorting_analyzer.unit_ids, unit_ids))

        new_data = dict()
        for key, arr in self.data.items():
            new_data[key] = arr[keep_unit_indices, :, :]

        return new_data

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask=None, verbose=False, **job_kwargs
    ):

        all_new_units = new_sorting_analyzer.unit_ids
        new_data = dict()
        counts = self.sorting_analyzer.sorting.count_num_spikes_per_unit()
        for key, arr in self.data.items():
            new_data[key] = np.zeros((len(all_new_units), arr.shape[1], arr.shape[2]), dtype=arr.dtype)
            for unit_index, unit_id in enumerate(all_new_units):
                if unit_id not in new_unit_ids:
                    keep_unit_index = self.sorting_analyzer.sorting.id_to_index(unit_id)
                    new_data[key][unit_index] = arr[keep_unit_index, :, :]
                else:
                    merge_group = merge_unit_groups[list(new_unit_ids).index(unit_id)]
                    keep_unit_indices = self.sorting_analyzer.sorting.ids_to_indices(merge_group)
                    # We do a weighted sum of the templates
                    weights = np.zeros(len(merge_group), dtype=np.float32)
                    for count, merge_unit_id in enumerate(merge_group):
                        weights[count] = counts[merge_unit_id]
                    weights /= weights.sum()
                    new_data[key][unit_index] = (arr[keep_unit_indices, :, :] * weights[:, np.newaxis, np.newaxis]).sum(
                        0
                    )
                    if new_sorting_analyzer.sparsity is not None:
                        chan_ids = new_sorting_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
                        mask = ~np.isin(np.arange(arr.shape[2]), chan_ids)
                        new_data[key][unit_index][:, mask] = 0

        return new_data

    def _get_data(self, operator="average", percentile=None, outputs="numpy"):
        if operator != "percentile":
            key = operator
        else:
            assert percentile is not None, "You must provide percentile=... if `operator=percentile`"
            key = f"percentile_{percentile}"

        if key not in self.data.keys():
            error_msg = (
                f"You have entered `operator={key}`, but the only operators calculated are "
                f"{list(self.data.keys())}. Please use one of these as your `operator` in the "
                f"`get_data` function."
            )
            raise ValueError(error_msg)

        templates_array = self.data[key]

        if outputs == "numpy":
            return templates_array
        elif outputs == "Templates":
            return Templates(
                templates_array=templates_array,
                sampling_frequency=self.sorting_analyzer.sampling_frequency,
                nbefore=self.nbefore,
                channel_ids=self.sorting_analyzer.channel_ids,
                unit_ids=self.sorting_analyzer.unit_ids,
                probe=self.sorting_analyzer.get_probe(),
            )
        else:
            raise ValueError("outputs must be `numpy` or `Templates`")

    def get_templates(self, unit_ids=None, operator="average", percentile=None, save=True, outputs="numpy"):
        """
        Return templates (average, std, median or percentiles) for multiple units.

        If not computed yet then this is computed on demand and optionally saved.

        Parameters
        ----------
        unit_ids : list or None
            Unit ids to retrieve waveforms for
        operator : "average" | "median" | "std" | "percentile", default: "average"
            The operator to compute the templates
        percentile : float, default: None
            Percentile to use for operator="percentile"
        save : bool, default: True
            In case, the operator is not computed yet it can be saved to folder or zarr
        outputs : "numpy" | "Templates", default: "numpy"
            Whether to return a numpy array or a Templates object

        Returns
        -------
        templates : np.array | Templates
            The returned templates (num_units, num_samples, num_channels)
        """
        if operator != "percentile":
            key = operator
        else:
            assert percentile is not None, "You must provide percentile=... if `operator='percentile'`"
            key = f"pencentile_{percentile}"

        if key in self.data:
            templates_array = self.data[key]
        else:
            if operator != "percentile":
                self._compute_and_append_from_waveforms([operator])
                self.params["operators"] += [operator]
            else:
                self._compute_and_append_from_waveforms([(operator, percentile)])
                self.params["operators"] += [(operator, percentile)]
            templates_array = self.data[key]

            if save:
                if not self.sorting_analyzer.is_read_only():
                    self.save()

        if unit_ids is not None:
            unit_indices = self.sorting_analyzer.sorting.ids_to_indices(unit_ids)
            templates_array = templates_array[unit_indices, :, :]
        else:
            unit_ids = self.sorting_analyzer.unit_ids

        if outputs == "numpy":
            return templates_array
        elif outputs == "Templates":
            return Templates(
                templates_array=templates_array,
                sampling_frequency=self.sorting_analyzer.sampling_frequency,
                nbefore=self.nbefore,
                channel_ids=self.sorting_analyzer.channel_ids,
                unit_ids=unit_ids,
                probe=self.sorting_analyzer.get_probe(),
                is_scaled=self.sorting_analyzer.return_scaled,
            )
        else:
            raise ValueError("`outputs` must be 'numpy' or 'Templates'")

    def get_unit_template(self, unit_id, operator="average"):
        """
        Return template for a single unit.

        Parameters
        ----------
        unit_id: str | int
            Unit id to retrieve waveforms for
        operator: str, default: "average"
             The operator to compute the templates

        Returns
        -------
        template: np.array
            The returned template (num_samples, num_channels)
        """

        templates = self.data[operator]
        unit_index = self.sorting_analyzer.sorting.id_to_index(unit_id)

        return np.array(templates[unit_index, :, :])


# compute_templates = ComputeTemplates.function_factory()
# register_result_extension(ComputeTemplates)
compute_designated_templates = ComputeDesignatedTemplates.function_factory()
register_result_extension(ComputeDesignatedTemplates)


class ComputeNoiseLevels(AnalyzerExtension):
    """
    Computes the noise level associated with each recording channel.

    This function will wraps the `get_noise_levels(recording)` to make the noise levels persistent
    on disk (folder or zarr) as a `WaveformExtension`.
    The noise levels do not depend on the unit list, only the recording, but it is a convenient way to
    retrieve the noise levels directly ine the WaveformExtractor.

    Note that the noise levels can be scaled or not, depending on the `return_scaled` parameter
    of the `SortingAnalyzer`.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object
    **kwargs : dict
        Additional parameters for the `spikeinterface.get_noise_levels()` function

    Returns
    -------
    noise_levels : np.array
        The noise level vector
    """

    extension_name = "noise_levels"
    depend_on = []
    need_recording = True
    use_nodepipeline = False
    need_job_kwargs = False
    need_backward_compatibility_on_load = True

    def __init__(self, sorting_analyzer):
        AnalyzerExtension.__init__(self, sorting_analyzer)

    def _set_params(self, **noise_level_params):
        params = noise_level_params.copy()
        return params

    def _select_extension_data(self, unit_ids):
        # this does not depend on units
        return self.data

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask=None, verbose=False, **job_kwargs
    ):
        # this does not depend on units
        return self.data.copy()

    def _run(self, verbose=False):
        self.data["noise_levels"] = get_noise_levels(
            self.sorting_analyzer.recording, return_scaled=self.sorting_analyzer.return_scaled, **self.params
        )

    def _get_data(self):
        return self.data["noise_levels"]

    def _handle_backward_compatibility_on_load(self):
        # The old parameters used to be params=dict(num_chunks_per_segment=20, chunk_size=10000, seed=None)
        # now it is handle more explicitly using random_slices_kwargs=dict()
        for key in ("num_chunks_per_segment", "chunk_size", "seed"):
            if key in self.params:
                if "random_slices_kwargs" not in self.params:
                    self.params["random_slices_kwargs"] = dict()
                self.params["random_slices_kwargs"][key] = self.params.pop(key)


register_result_extension(ComputeNoiseLevels)
compute_noise_levels = ComputeNoiseLevels.function_factory()
