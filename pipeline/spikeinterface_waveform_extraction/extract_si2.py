#!/usr/bin/env python
# coding: utf-8

# In[1]:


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
warnings.filterwarnings('default')

get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt
from pprint import pprint

import numpy as np
import pandas as pd

from IPython.display import HTML
from pathlib import Path
import os
from tkinter import Tk
from tkinter import filedialog
import spikeinterface_v2 as si

from DemoReadSGLXData.readSGLX import readMeta, SampRate, makeMemMapRaw, ExtractDigital
from findT import find_tEnd_from_KS, find_tTurn_from_KS
from collections import defaultdict
from my_spike_tools import *


# In[2]:


import matplotlib.pyplot as plt

from spikeinterface_v2 import download_dataset
from spikeinterface_v2 import create_sorting_analyzer, load_sorting_analyzer
import spikeinterface_v2.extractors as se

import spikeinterface_v2.full as si
import spikeinterface_v2.extractors as se
import spikeinterface_v2.preprocessing as spre
import spikeinterface_v2.sorters as ss
import spikeinterface_v2.postprocessing as spost
import spikeinterface_v2.qualitymetrics as sqm
import spikeinterface_v2.comparison as sc
import spikeinterface_v2.exporters as sexp
import spikeinterface_v2.curation as scur
import spikeinterface_v2.widgets as sw

global_job_kwargs = dict(n_jobs=-1, chunk_duration="1s")
si.set_global_job_kwargs(**global_job_kwargs)


# In[3]:


import re
save_dir = r"Z:\Koji\Neuropixels\1818\avgWaveForms"
session_list = ['1120'] # session date
Session_num = len(session_list)
# Session_dirs = 
KS_dirs = [rf"Z:\Koji\Neuropixels\1818\1818_{sess}2025_g0\1818_{sess}2025_g0_imec0\kilosort4" for sess in session_list]
print(KS_dirs)
bin_dirs = [str(Path(ks_dir).parent) for ks_dir in KS_dirs]
# ni_bin_dirs = [str(Path(bin_dir).parent) for bin_dir in bin_dirs]
ni_bin_dirs = [str(Path(bin_dir).parent) for bin_dir in bin_dirs]
bin_files = []
ni_files = []
for bin_dir in bin_dirs:
    bin_dir_path = Path(bin_dir)
    for file in bin_dir_path.glob("*.bin"):
        if re.search(r"_tcat\.imec0\.ap\.bin$", file.name):
            bin_files.append(str(file))

for ni_bin_dir in ni_bin_dirs:
    ni_bin_dir_path = Path(ni_bin_dir)
    for file in ni_bin_dir_path.glob("*.bin"):
        if re.search(r"_tcat\.nidq\.bin$", file.name):
            ni_files.append(str(file))
print(bin_dirs[0])
print(bin_files[0])
print(ni_files[0])
# check existence of files
for bin_file in bin_files:
    if not Path(bin_file).exists():
        print(bin_file)
for ni_file in ni_files:
    if not Path(ni_file).exists():
        print(ni_file)

# Other parameters about what data to read

tagging=True      # if you did spike sorting with tagging period--> True

tStart = 0        # in seconds
# tEnd = 1680       # this is kind of cumbersome to find the end time manually, need to ask the way to do this easier.
# tEnd = [1850,2350,2050,1680,1610,1530,1800,1570,1800,1800,1630]
'''
Which digital word to read. 
For imec, there is only 1 digital word, dw = 0.
For NI, digital lines 0-15 are in word 0, lines 16-31 are in word 1, etc.
'''
dw = 0    


'''
Which lines within the digital word, zero-based
Note that the SYNC line for PXI 3B is stored in line 6.
'''
if tagging:
    dLineList = [0,7]  # I currently use digital line 0 as strobe timing and line 7 as LED stimulation.
else:
    dLineList = [0]

# Find tEnd from kilosort output first instead of manually
# read kilosort output

binFullPath = bin_files
binFullPath = [Path(bfp) for bfp in binFullPath]
spike_dir = [os.path.dirname(bfp) for bfp in binFullPath]

if tagging:
    kilosort_dir = "kilosort4"
else:
    kilosort_dir = "kilosort4_wotag"

meta = [readMeta(bfp) for bfp in binFullPath]
sRate = [SampRate(m) for m in meta]
spike_seconds_list = [np.load(os.path.join(sd, kilosort_dir, "spike_times.npy"))/sr for sd, sr in zip(spike_dir, sRate)]
strobe_seconds_path_list = [os.path.join(sd, kilosort_dir, "strobe_seconds.npy") for sd in spike_dir]
spike_seconds_path_list = [os.path.join(sd, kilosort_dir, "spike_seconds.npy") for sd in spike_dir]
stimulation_seconds_path_list = [os.path.join(sd, kilosort_dir, "stimulation_seconds.npy") for sd in spike_dir]
spike_times_list = [np.load(os.path.join(sd, kilosort_dir, "spike_times.npy")) for sd in spike_dir]

# The stim line (NIDQ digital line 7) also carries protocol markers and >1 s epochs that are not light.
# Load it through the splitter (postanalysis/data_loader.py) and keep the light pulses only: the regular
# pulse series, i.e. the single pulses every 2 s and the 10 Hz trains. NOTE: the index arithmetic further
# down (the first 120 entries = single pulses, then 20 trains x 10) was written assuming that markers and
# epochs were absent from this array; it is left as it was.
_postanalysis = (Path(__file__).resolve().parents[2] if '__file__' in globals() else Path.cwd().parents[1]) / 'postanalysis'
sys.path.append(str(_postanalysis))
from data_loader import load_stim_line
stimulation_seconds_list = [load_stim_line(sd+'/kilosort4')['pulse_on'] for sd in spike_dir]
spike_seconds_adj_list = [np.load(sd+'/kilosort4/spike_seconds_adj.npy') for sd in spike_dir]
spike_clusters_list = [np.load(sd+'/kilosort4/spike_clusters.npy') for sd in spike_dir]
spike_label_list = [pd.read_csv(sd+'/kilosort4qMetrics/templates._bc_unit_labels.tsv', sep='\t') for sd in spike_dir]
good_units_list = [sl[sl["unitType"] == 1].index for sl in spike_label_list]
mua_units_list = [sl[sl["unitType"] == 2].index for sl in spike_label_list]

print(good_units_list[0].shape)

# sample indices of the same line; NOT split (every edge in an old folder). Only assigned below, never used.
stimulation_times_list = [np.load(sd+'/kilosort4/stimulation_times.npy') for sd in spike_dir]


# In[4]:


nidq_bin = rf"Z:\Koji\Neuropixels\1818\1818_11202025_g0\1818_11202025_g0_tcat.nidq.bin"
nidq_bin = Path(nidq_bin)
# meta = [readMeta(bfp) for bfp in binFullPath]
meta2 = readMeta(nidq_bin)
sRate2 = SampRate(meta2)
sRate2


# In[5]:


base_folder = rf'Z:\Koji\Neuropixels\1818'
session_list = ['1818_11202025_g0']
# spikeglx_folder = base_folder / 'Rec_1_10_11_2021_g0'
spikeglx_folder = base_folder + '/1818_11202025_g0' 


# In[6]:


spikeglx_folder = rf"Z:\Koji\Neuropixels\1818\1818_11202025_g0\1818_11202025_g0_imec0"
stream_names, stream_ids = si.get_neo_streams('spikeglx', spikeglx_folder)
stream_names


# In[7]:


from neo.rawio import SpikeGLXRawIO
reader = SpikeGLXRawIO(dirname=spikeglx_folder)
reader.parse_header()
print("Available streams:", reader.header["signal_streams"]["name"]) 


# In[8]:


import os
print(os.listdir(spikeglx_folder))


# In[9]:


import neo, spikeinterface_v2
print(f"neo: {neo.__version__}, spikeinterface: {spikeinterface_v2.__version__}")


# In[10]:


raw_rec = si.read_spikeglx(spikeglx_folder, stream_name='imec0.ap', load_sync_channel=False)
raw_rec



# In[11]:


raw_rec.get_probe().to_dataframe()


# In[12]:


rec1 = si.highpass_filter(raw_rec, freq_min=400.)
bad_channel_ids, channel_labels = si.detect_bad_channels(rec1)
rec2 = rec1.remove_channels(bad_channel_ids)
print('bad_channel_ids', bad_channel_ids)
rec3 = si.phase_shift(rec2)
rec4 = si.common_reference(rec3, operator="median", reference="global")
rec = rec4


# In[13]:


KS_dir = rf'Z:\Koji\Neuropixels\1818\1818_11202025_g0\1818_11202025_g0_imec0\kilosort4'

sorting = se.KiloSortSortingExtractor(
    folder_path=KS_dir,
    exclude_unitTypes=[0,3],
    # keep_good_only=True,
    remove_empty_units=True,
)


# In[14]:


sorting


# In[15]:


tTurn = find_tTurn_from_KS(spike_seconds_list[0])
tTurn = int(tTurn)  # convert to integer seconds
behavioral_sorting = sorting.time_slice(start_time=None, end_time=tTurn) # warning: tTurn should be in seconds
tagging_sorting = sorting.time_slice(start_time=tTurn, end_time=None) # warning: tTurn should be in seconds
behavioral_rec = rec.time_slice(start_time=None, end_time=tTurn)
tagging_rec = rec.time_slice(start_time=tTurn, end_time=None)


# In[16]:


tTurn


# In[32]:


os.getcwd()


# In[33]:


# Manually remove the analyzer_beh folder if it exists
import shutil
sel = 'analyzer_beh'
analyzer_path = os.path.join(spikeglx_folder, sel)
if os.path.exists(analyzer_path):
    try:
        shutil.rmtree(analyzer_path)
        print(f"Successfully removed {analyzer_path}")
    except PermissionError as e:
        print(f"Permission error removing {analyzer_path}: {e}")
        print("Try closing any programs that might be accessing the folder")
    except Exception as e:
        print(f"Error removing {analyzer_path}: {e}")


# In[34]:


# Try creating without overwrite first, if exists use timestamp
if os.path.exists(analyzer_path):
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    analyzer_path = f'analyzer_beh_{timestamp}'
    print(f"Using folder: {analyzer_path}")

behavioral_analyzer = create_sorting_analyzer(behavioral_sorting, behavioral_rec, sparse=True, format="binary_folder", folder=analyzer_path, overwrite=False)
# behavioral_analyzer


# In[35]:


behavioral_analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=1000)
behavioral_analyzer.compute("waveforms",  ms_before=0.3,ms_after=0.7, **global_job_kwargs)
behavioral_analyzer.compute("templates", operators=["average", "median", "std"])
behavioral_analyzer.compute("noise_levels")
# # behavioral_analyzer.compute("isi_violations", threshold=0.3, window_ms=1.0)
templates_extension = behavioral_analyzer.get_extension("templates")


# In[36]:


print("Tagging Rec Sampling Frequency:", tagging_rec.get_sampling_frequency())
print("Tagging Sorting Sampling Frequency:", tagging_sorting.get_sampling_frequency())
# print freq of original rec and sorting
print(" Rec Sampling Frequency:", rec.get_sampling_frequency())
print("Sorting Sampling Frequency:", sorting.get_sampling_frequency())


# In[37]:


pre_stim = -0.015  # 15 ms before stimulation
post_stim = 0.025  # 25 ms after stimulation
bin_size = 0.001
sr = sRate2  # in Hz
stimulation_seconds = stimulation_seconds_list[0]
stimulation_times = stimulation_times_list[0]
pre_window = pre_stim * sRate2
post_window = post_stim * sRate2

pre_stim_for10hz = -1  # 1s before stimulation
post_stim_for10hz = 3  # 3s after stimulation
pre_window_for10hz = pre_stim_for10hz * sRate2
post_window_for10hz = post_stim_for10hz * sRate2

pre_window


# In[38]:


offset = 0

# print('stimulation_seconds', stimulation_seconds.shape)

stimulation_seconds = stimulation_seconds_list[0]
print('stimulation_seconds', stimulation_seconds.shape)

stimulation_seconds = stimulation_seconds # adjust to start from tTurn


stimulation_seconds_for10hz = stimulation_seconds[np.arange(120+offset,320+offset,10)]
stimulation_seconds_use = np.concatenate(
    [stimulation_seconds[offset:120+offset],
    stimulation_seconds[np.arange(120+offset,320+offset,10)]
    ]
)

slice_stimulation_seconds_for10hz = stimulation_seconds_for10hz - tTurn 
slice_stimulation_seconds_use = stimulation_seconds_use - tTurn

# slice_stimulation_seconds_use
slice_stimulation_times = slice_stimulation_seconds_use * sRate2
slice_stimulation_times_for10hz = slice_stimulation_seconds_for10hz * sRate2

# stimulation_seconds * sRate2-stimulation_times_list[0]  # check if the first stimulation time is 0
slice_stimulation_seconds_use
###TODO: TO BE CHECKED!!!


# In[39]:


stimulation_windows = create_windows_from_events(
    stim_sec=stimulation_seconds_use,
    tTurn_sec=tTurn,
    pre_stim=pre_stim,
    post_stim=post_stim,
)
stimulation_windows_for10hz = create_windows_from_events(
    stim_sec=stimulation_seconds_for10hz,
    tTurn_sec=tTurn,
    pre_stim=pre_stim_for10hz,
    post_stim=post_stim_for10hz,
)

all_windows = combine_event_windows(
    stimulation_windows,
    stimulation_windows_for10hz,
    sort_final_list=True,
    make_unique_final_list=True,
)

global_spike_indices = select_spikes_by_time_windows(
    sorting=tagging_sorting,
    recording=tagging_rec,
    time_windows_sec=all_windows,
    freq = sRate[0]
)

global_spike_indices


# In[40]:


tTurn = 600
tTurn = int(tTurn)  # convert to integer seconds
# tagging_sorting = sorting.time_slice(start_time=300, end_time=900) 
# tagging_rec = rec.time_slice(start_time=300, end_time=900)
frame_Turn = tTurn * sRate[0]
tagging_sorting = sorting.frame_slice(start_frame=frame_Turn, end_frame=None)
tagging_rec = rec.frame_slice(start_frame=frame_Turn, end_frame=None)
# sr = sRate[0]  # in Hz
# tagging_sorting = sorting.frame_slice(start_frame=300*sr, end_frame=900*sr)
# tagging_rec = rec.frame_slice(start_frame=300*sr, end_frame=900*sr)

# Try creating without overwrite first, if exists use timestamp
sel = 'analyzer_tag'
tag_analyzer_folder = os.path.join(spikeglx_folder, sel)
if os.path.exists(tag_analyzer_folder):
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag_analyzer_folder = f'analyzer_tag_{timestamp}'
    print(f"Using folder: {tag_analyzer_folder}")

tag_analyzer = create_sorting_analyzer(tagging_sorting, tagging_rec, sparse=True, format="binary_folder", folder=tag_analyzer_folder, overwrite=False)
tag_analyzer.compute("random_spikes", method="uniform", max_spikes_per_unit=1000)


# In[41]:


tag_analyzer.compute("user_specified_spikes", selected_global_indices=global_spike_indices)
tag_analyzer.compute("designated_waveforms",  ms_before=0.3,ms_after=0.7, **global_job_kwargs)
tag_analyzer.compute("designated_templates",  operators=["average", "median", "std"])


# In[42]:


# Find the most recent analyzer_tag folder for file paths
import glob
tag_folders = glob.glob('analyzer_tag*')
if tag_folders:
    tag_folder = max(tag_folders, key=os.path.getmtime)
    waveforms_path = rf'{tag_folder}\extensions\designated_waveforms\waveforms.npy'
    tmp_npy = np.load(waveforms_path)
    print(f"Loading from: {waveforms_path}")
    print(tmp_npy.shape)
else:
    print("No analyzer_tag folder found")


# In[43]:


# Find the most recent analyzer_tag folder for file paths
import glob
tag_folders = glob.glob('analyzer_tag*')
if tag_folders:
    tag_folder = max(tag_folders, key=os.path.getmtime)
    used_spikes_path = rf'{tag_folder}\extensions\designated_waveforms\used_spikes.npy'
    tmp_npy = np.load(used_spikes_path)
    print(f"Loading from: {used_spikes_path}")
    print(tmp_npy)  # ('sample_index', 'int64'), ('unit_index', 'int64'), ('segment_index', 'int64')
else:
    print("No analyzer_tag folder found")


# In[57]:


# Load analyzers - handle dynamic folder names
import glob

# Find the most recent analyzer folders
tag_folders = glob.glob(os.path.join(spikeglx_folder, 'analyzer_tag*'))
beh_folders = glob.glob(os.path.join(spikeglx_folder, 'analyzer_beh*'))

if tag_folders:
    tag_folder = max(tag_folders, key=os.path.getmtime)  # Get most recent
    print(f"Loading tag analyzer from: {tag_folder}")
    tag_analyzer = load_sorting_analyzer(folder=tag_folder, format='binary_folder')
else:
    print("No analyzer_tag folder found")

if beh_folders:
    beh_folder = max(beh_folders, key=os.path.getmtime)  # Get most recent  
    print(f"Loading behavioral analyzer from: {beh_folder}")
    behavioral_analyzer = load_sorting_analyzer(folder=beh_folder, format='binary_folder')
else:
    print("No analyzer_beh folder found")


# In[58]:


waveformVisualization_template(
    tag_analyzer,
    unit_id=1,
    title='Tagging',
    main_channel=True,
    max_subplots=9, # Uniformly sample 9 spikes
    designated=True,
    use_template=False,
    # save_path=os.path.join(save_fig_dir_tag, f"unit_{unit_id}_tagging_waveforms.png")
    save_path = rf"Z:\Koji\Neuropixels\1818\1818_11202025_g0\1818_11202025_g0_imec0\kilosort4\rwf_tagged\si_exteacted\tagging"
)
# -0.3 to 0.7
# tag criteria


# In[59]:


unit_id_list = behavioral_analyzer.sorting.unit_ids

for unit_id in unit_id_list:

    # father_save_dir = rf"result_0131\all_channels"
    father_save_dir = rf"Z:\Koji\Neuropixels\1818\1818_11202025_g0\1818_11202025_g0_imec0\kilosort4\rwf_tagged\si_extracted"
    if not os.path.exists(father_save_dir):
        os.makedirs(father_save_dir)
    # savd_fig_dir_beh = rf"result_0131\behavioral"
    # save_fig_dir_tag = rf"result_0131\tagging"
    savd_fig_dir_beh = os.path.join(father_save_dir, 'behavioral')
    save_fig_dir_tag = os.path.join(father_save_dir, 'tagging')

    if not os.path.exists(savd_fig_dir_beh):
        os.makedirs(savd_fig_dir_beh)
    if not os.path.exists(save_fig_dir_tag):
        os.makedirs(save_fig_dir_tag)

    waveformVisualization_template(
        behavioral_analyzer,
        unit_id=unit_id,
        title='Behavioral',
        main_channel=True,
        max_subplots=9, # Uniformly sample 9 spikes
        designated=False,
        use_template=True,
        save_path=savd_fig_dir_beh
    )

    waveformVisualization_template(
        tag_analyzer,
        unit_id=unit_id,
        title='Tagging',
        main_channel=True,
        max_subplots=10, 
        designated=True,
        use_template=False,
        save_path=save_fig_dir_tag
    )


# In[60]:


import numpy as np

tag_analyzer = load_sorting_analyzer(folder=os.path.join(spikeglx_folder, 'analyzer_tag'), format='binary_folder')
behavioral_analyzer = load_sorting_analyzer(folder=os.path.join(spikeglx_folder, 'analyzer_beh'), format='binary_folder')
# unit_id_list = [0]
unit_id_list = behavioral_analyzer.sorting.unit_ids

beh_template_ext = behavioral_analyzer.get_extension("templates")
# tag_template_ext = tag_analyzer.get_extension("templates") 
tag_template_ext = tag_analyzer.get_extension("designated_templates") 

beh_wf_ext = behavioral_analyzer.get_extension("waveforms")
tag_wf_ext = tag_analyzer.get_extension("designated_waveforms")

conv_sim_dict = {}


for unit_id in unit_id_list:
    beh_wf = None
    tag_wf = None

    if beh_template_ext is not None:
        try:
            beh_wf = beh_template_ext.get_unit_template(unit_id, operator="median")
        except ValueError:
            print(f"Unit {unit_id}: Behavioral median template not pre-computed, computing on demand.")
            beh_template_ext.get_templates(unit_ids=[unit_id], operator="median", save=True)
            beh_wf = beh_template_ext.get_unit_template(unit_id, operator="median")
    else:
        if beh_wf_ext is None:
            raise ValueError(f"For behavioral_analyzer, 'templates' extension is missing and 'waveforms' extension is also missing. Cannot compute median template for unit {unit_id}.")
        print(f"Unit {unit_id}: Behavioral templates extension not found, calculating median from waveforms.")
        beh_waveforms_for_unit = beh_wf_ext.get_waveforms_one_unit(unit_id, force_dense=True)
        if beh_waveforms_for_unit.shape[0] == 0:
            print(f"Warning: No waveforms found for unit_id: {unit_id} in behavioral_analyzer. Skipping.")
            continue
        beh_wf = np.median(beh_waveforms_for_unit, axis=0)

    if tag_wf_ext is None:
        raise ValueError(f"For tag_analyzer, 'templates' extension is missing and 'designated_waveforms' extension is also missing. Cannot compute median template for unit {unit_id}.")
    print(f"Unit {unit_id}: Tagging templates extension not found, calculating median from designated waveforms.")
    tag_waveforms_for_unit = tag_wf_ext.get_waveforms_one_unit(unit_id, force_dense=True)
    if tag_waveforms_for_unit.shape[0] == 0:
        print(f"Warning: No designated waveforms found for unit_id: {unit_id} in tag_analyzer. Skipping.")
        continue # Skip to next unit if no waveforms
    tag_wf = np.median(tag_waveforms_for_unit, axis=0)

    # print(f"Unit {unit_id}: Behavioral median waveform shape: {beh_wf.shape}")
    # print(f"Unit {unit_id}: Tagging median waveform shape: {tag_wf.shape}")

    dot_similarity = compute_waveform_similarity_dot_product(beh_wf, tag_wf, behavioral_analyzer, tag_analyzer, unit_id)
    print("dot sim",dot_similarity)

    convolution_result = compute_waveform_similarity_convolution(beh_wf, tag_wf, behavioral_analyzer, tag_analyzer, unit_id)
    print("conv sim",convolution_result)
    conv_sim_dict[unit_id] = convolution_result


# In[61]:


### USE CONVOLUTION，threshold = 0.6
# store those with conv sim > 0.6 in a csv named non_artifact_units.csv
conv_sim_thres = 0.6
non_artifact_units = [unit_id for unit_id, sim in conv_sim_dict.items() if sim > conv_sim_thres]
non_artifact_units_df = pd.DataFrame(non_artifact_units, columns=['unit_id'])
non_artifact_units_df.to_csv(rf"Z:\Koji\Neuropixels\1818\1818_11202025_g0\1818_11202025_g0_imec0\kilosort4\rwf_tagged\si_extracted\non_artifact_units.csv", index=False)


# In[ ]:




