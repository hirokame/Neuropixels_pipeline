# postanalysis/ — loaders for the pipeline's outputs

`data_loader.py` is the one place that knows where each preprocessing output sits and how to read it.
The analysis repositories (`Shank3B_NP2_DA`, `CWCCW_NP2_DA`) link this folder in and import from it.

| Name | Reads |
|---|---|
| `load_session_data(mouse_id, day, base_path, ...)` | finds a session's files and returns a `DataPaths` |
| `SpikeDataLoader` | Kilosort output, with BombCell labels |
| `LFPDataLoader` | the `LFP/` folder |
| `DLCDataLoader` | DeepLabCut `.h5` |
| `PhotometryDataLoader` | TDT dF/F (`*_dFF.mat`) or dF/F recomputed from the demodulated traces |
| `StrobeDataLoader` | camera strobe times |
| `VAMEDataLoader` | VAME motif labels |
| `derive_da_state` | dopamine state from a dF/F trace |

```python
from postanalysis import load_session_data, print_data_summary

paths = load_session_data(mouse_id="3546", day="01072026", base_path="/path/to/data")
print_data_summary(paths)
```

`day` may be `MMDDYYYY`, `YYYY-MM-DD`, `YYMMDD` or `YYYYMMDD`.

`DataPaths` still carries the CW/CCW task's event-file fields (`event_corner`, `event_licking`,
`event_reward`, `event_condition_switch`); they stay empty for a session with no `Event/` folder. The
loader for those files, `EventDataLoader`, is in `CWCCW_NP2_DA`.
