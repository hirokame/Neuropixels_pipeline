# Waveform extraction (SpikeInterface)

Code behind the `spikeinterface` and `waveform_metrics` stages of `run_full_pipeline.py`. The folder
was set up by Jiarui Sun; until 2026-12-08 it was git-ignored and existed only on an external drive.

| File | What |
|---|---|
| `spikeinterface_v2/` | a **modified copy of SpikeInterface**, renamed so it can sit beside an installed `spikeinterface`. See below |
| `my_spike_tools.py` | `waveformPrepare_template` (called by the `waveform_metrics` stage), event windows, spike selection by time window, waveform similarity (dot product, convolution), waveform plots |
| `findT.py` | end of recording and start of the tagging period from Kilosort and stimulation times |
| `extract_si2.py` | export of the notebook the extraction was first done with by hand (mouse 1818, hard-coded paths). Kept as the record of those parameters; the pipeline does not call it |

Not tracked: `analyzer_beh/` and `analyzer_tag/` (example analyzers), the notebooks (`extract_si2.ipynb`
is 68 MB with its outputs), and a second copy of `DemoReadSGLXData/`.

## `spikeinterface_v2`

- It adds four names that upstream SpikeInterface does not have, in `core/analyzer_extension_core.py`
  and `core/__init__.py`: `ComputeDesignatedWaveforms`, `compute_designated_waveforms`,
  `ComputeDesignatedTemplates`, `compute_designated_templates`. `my_spike_tools.py` uses them.
- It is **not** SpikeInterface 0.102.3. Compared file by file (after undoing the rename) with an
  installed 0.102.3, 189 of its 317 Python files differ and nine files of 0.102.3 are absent; against
  0.102.2, 171 differ. Its files carry two dates on the drive, March 2025 (139 files) and July 2025
  (175), so it may mix two states. Which release it started from, and what else
  was changed by hand, has not been established.
- It reads its version from the installed `spikeinterface` package (`importlib.metadata`), so a
  `spikeinterface` must be installed beside it, and `__version__` reports that package's version, not
  this copy's.
- SpikeInterface is MIT-licensed; the upstream licence is in `spikeinterface_v2/LICENSE`.
