import numpy as np

def find_tEnd_from_KS(spike_seconds):
    """
    find tEnd from KS
    """
    tEnd = spike_seconds[-1]
    # tEnd = int(tEnd)
    return tEnd

def find_tTurn_from_KS(stimulation_seconds):
    """
    find tTurn from KS
    """
    # compute the difference between each stimulation time, add a 0 at the beginning
    stimulation_seconds = np.array(stimulation_seconds)
    stimulation_seconds = np.insert(stimulation_seconds, 0, 0)
    diff = np.diff(stimulation_seconds)
    # print('diff: ',diff)
    # find the index of the maximum difference
    max_diff_index = np.argmax(diff)
    # print('max, ', max_diff_index)
    # find the time of the maximum difference
    tTurn = stimulation_seconds[max_diff_index+1]
    print('tTurn: ', tTurn)
    return tTurn

def find_proximal_spike_id(spike_times, tTurn, sRate):
    """
    find the first spike after tTurn
    """
    # find the index of the first spike after tTurn
    tTurn = tTurn * sRate
    spike_times_bool = spike_times > tTurn
    arr = np.where(spike_times_bool)
    spike_index = spike_times[arr[0][0]]
    return spike_index
