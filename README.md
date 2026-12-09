# Neuropixels + photometry preprocessing pipeline

Takes one recording session from raw SpikeGLX and TDT files to the products every analysis starts
from: sorted and curated units, event times on one clock, waveform metrics, cell-type labels, LFP,
and dopamine dF/F. Nothing in this repository depends on the behavioural task.

Task-specific analyses were split out on 2026-12-08 and live in their own repositories:

| Repository | What it holds |
|---|---|
| `Neuropixels_pipeline` (this one) | preprocessing and the loaders that read its outputs |
| `Shank3B_NP2_DA` | free-moving (open-field) analyses, including `analyses_openfield.py` |
| `CWCCW_NP2_DA` | CW/CCW corner-task analyses, the task event loader, the model scripts, SeqNMF, the video generator |

The state before the split is tagged `pre-split-2026-12-08`.

## Layout

```
run_full_pipeline.py     the driver: one session in, all stages out
Preprocessing/           BombCell.m, SGLXMetaToCoords.m (MATLAB)
DemoReadSGLXData/        readSGLX.py, used to read NIDQ digital lines and meta files
Matlab4TDT/              TDT photometry: demodulation and dF/F (needs the bundled pMAT)
pipeline/Unitmatch/      cross-session unit matching (MATLAB; a modified copy of UnitMatch)
pipeline/spikeinterface_waveform_extraction/
                         waveform extraction: a modified SpikeInterface and my_spike_tools.py
postanalysis/            data_loader.py (loaders for the outputs below) and cell_typing.py
```

## Stages of `run_full_pipeline.py`

| Stage | What it does |
|---|---|
| `rawcheck` | integrity check of the raw AP file and its sync channel |
| `catgt` | CatGT: concatenation, artefact correction, edge extraction for TPrime |
| `channelmap` | `SGLXMetaToCoords.m` makes the Kilosort channel map from the probe meta file |
| `kilosort` | Kilosort4 |
| `digital` | NIDQ digital lines to `<label>_seconds.npy`, and `spike_seconds.npy` |
| `tprime` | TPrime aligns spike times to the NIDQ clock (`spike_seconds_adj.npy`) |
| `mask` | marks spikes within ± `--mask-tol-ms` of stimulation edges |
| `bombcell` | BombCell quality metrics and unit labels (`kilosort4qMetrics/`) |
| `spikeinterface` | builds `analyzer_beh` (and `analyzer_tag` for tagging sessions) |
| `waveform_metrics` | template metrics, autocorrelograms, ISI histograms, unit locations, waveforms |
| `classify` | cell types from waveform and firing pattern (MSN, FSI, TAN, UIN, Axon) |
| `lfp_csd` | LFP at 1 kHz, 0.5–300 Hz; reference set by `--lfp-reference` (default `none`) |
| `rastermap` | Rastermap embeddings of the curated units, for a first look at a session |

```bash
python run_full_pipeline.py --data-root /path/to/data --sessions <session_g0> --steps all --matlab matlab
python run_full_pipeline.py --data-root /path/to/data --steps kilosort,bombcell,spikeinterface
python run_full_pipeline.py --data-root /path/to/data --steps lfp_csd --lfp-reference none
```

`--dry-run` prints what each stage would do. `--overwrite-analyzer`, `--overwrite-bombcell` and
`--overwrite-lfp` rebuild an output that already exists.

## Known gaps

- **`spikeinterface` and `waveform_metrics` run on a modified copy of SpikeInterface**
  (`pipeline/spikeinterface_waveform_extraction/spikeinterface_v2`), not on the installed package.
  It is an older code base with four added extensions; which release it started from is not
  established. See that folder's README. If the copy cannot be imported, these stages log a message
  and skip instead of failing, and `classify` then skips for lack of metrics.
- **Cell types are assigned by `postanalysis/cell_typing.py`** (classifier version 2, written to the
  output CSV). `Shank3B_NP2_DA` holds an identical copy that two of its scripts import directly; the
  two must be changed together.
- **The `digital` stage hard-codes the task wiring.** Lines are named 0 = strobe, 1 = licking,
  2 = reward, 4 = Trialstart, `--stim-line` (7) = stimulation, and all but the strobe are extracted
  only with `--tagging`. A session whose wiring differs needs `--digital-lines`.
- **The stim line (NIDQ digital line 7) carries three kinds of event, and only one of them is light.**
  On the CW/CCW corner-task rig one session can hold:
  1. ~50 ms protocol start / end markers;
  2. epochs longer than 1 s — on mouse 1818 these are the Bonsai `Stim` column, a **task-state flag**
     (on at a water inside a CCW block, off exactly at the block end, 14/14 blocks, never during CW)
     with **no light delivered**; on 5972 09-09 / 09-10 they are instead a fixed 600 s ON / 600 s OFF
     protocol. Which of the two a session has cannot be told from the file;
  3. short pulses in regular series — **only these are light** (1818: 1.9 ms x 10 at 10 Hz, 20 trains,
     after Bonsai has stopped; 9153 / 9302: single ~1 ms pulses every 2 s, then 10 Hz trains).

  Verified 2026-12-08 by decoding the raw NIDQ digital word (`CWCCW_NP2_DA/decode_nidq_lines.py`;
  `CWCCW_NP2_DA/CLAUDE.md` items 4–5 hold the detail). **Since 2026-12-08 the three are kept apart.**
  The classifier is `split_stim_line` in `postanalysis/data_loader.py` (tests:
  `postanalysis/test_split_stim_line.py`). The `digital` stage now writes
  `stimulation[_off]_seconds.npy` = light pulses only, `taskflag[_off]_seconds.npy` = the >1 s epochs,
  `stimmarker[_off]_seconds.npy` = the other short pulses, and `stimline_all[_off]_seconds.npy` = every
  edge. **Folders written before that date still hold every edge in `stimulation_seconds.npy`** (the
  server is read-only, so they are not rewritten): read the line with `load_stim_line(kilosort_dir)`,
  which splits an old folder when it is read and returns the same dict for a new one. Never
  `np.load("stimulation_seconds.npy")` directly. An epoch (`epoch_on` / `taskflag`) is **not known to be
  light**; say "line-7 epoch". Remaining gap: `extract_si2.py` still assumes "the first 120 pulses are
  single pulses, then 20 trains x 10" by index; it now receives light pulses only, but that count is
  not checked against `train_id`.
- CatGT and TPrime default to Windows install paths (`--catgt-dir`, `--tprime-exe`).

## Dopamine photometry (TDT)

`Matlab4TDT/TDT_main.m` runs `TDT_demod.m` (demodulation, saved as `*_UnivRAW_offdemod.mat`) and
`TDT_dFF_stage2.m` (dF/F, saved as `*_dFF.mat`). See `Matlab4TDT/README.md`.
`postanalysis/data_loader.py` (`PhotometryDataLoader`) can also recompute dF/F from the demodulated
traces when a session is loaded (`dff_source='offdemod'`); its low-pass and detrending arguments are
then the preprocessing parameters.

## Cross-session unit matching

Extract raw waveforms for the sessions to match, run the UnitMatch MATLAB pipeline in
`pipeline/Unitmatch/MATLAB/`, and read `UniqueIDConversion` from `Unitmatch.mat`. See `pipeline/README.md`.
(The waveform-extraction helper folder, `pipeline/Unitmatch/for_RawWaveform_extraction/`, is git-ignored.)

## Session folder

```
<session>_g0/
├── <session>_g0_imec0/
│   ├── *.ap.bin, *.ap.meta        raw AP data
│   ├── kilosort4/                 spike_times, spike_clusters, *_seconds.npy, template_metrics.csv,
│   │                              waveform_*.npy, unit_classification_rulebased.csv
│   ├── kilosort4qMetrics/         BombCell output
│   ├── analyzer_beh/, analyzer_tag/
│   └── LFP/
├── *.nidq.bin                     NIDQ digital I/O
└── *.nidq.xa_0_500.txt            TPrime sync file
```

## Dependencies

- Python: spikeinterface, kilosort, numpy, pandas, scipy, matplotlib, rastermap
- MATLAB: BombCell, `SGLXMetaToCoords.m`, the TDT scripts
- External tools: CatGT, TPrime
