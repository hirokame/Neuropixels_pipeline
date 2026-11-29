function BombCell(ephysKilosortPath, ephysRawFile, savePath)
    % This function runs BombCell quality metrics on a single session.
    % It is called from the Python pipeline.
    %
    % ARGS:
    %   ephysKilosortPath (char): Path to the Kilosort output directory.
    %   ephysRawFile (char): Path to the raw ephys .bin file.
    %   savePath (char, optional): Path to save the output files. Defaults to ephysKilosortPath.

    if nargin < 3 || isempty(savePath)
        savePath = ephysKilosortPath;
    end

    [ephysRawFileDir, ephysRawFileName, ~] = fileparts(ephysRawFile);
    metaFile = fullfile(ephysRawFileDir, [ephysRawFileName, '.meta']);
    
    if ~exist(metaFile, 'file')
        error('BombCell:NoMetaFile', 'Could not find .meta file. Looked for: %s', metaFile);
    end
    ephysMetaDirStruct = dir(metaFile);
     
    % Ensure savePath exists
    if ~exist(savePath, 'dir')
        mkdir(savePath);
    end

    kilosortVersion = 4;
    gain_to_uV = NaN;

    [spikeTimes_samples, spikeClusters, templateWaveforms, templateAmplitudes, pcFeatures, ...
        pcFeatureIdx, channelPositions] = bc.load.loadEphysData(ephysKilosortPath, savePath);

    param = bc.qm.qualityParamValues(ephysMetaDirStruct, ephysRawFile, ephysKilosortPath, gain_to_uV, kilosortVersion);
    
    % Force internal saving paths to use the provided savePath
    param.ephysKilosortPath = savePath; 
    
    param.nChannels = 385;
    param.nSyncChannels = 1;
    param.maxPercSpikesMissing = 70; 
    param.minPresenceRatio = 0.500; 
    param.minNumSpikes = 200;
    param.hillOrLlobetMethod = 0;
    param.maxRPVviolations = 0.2000;

    % --- 2026-09-21 changes -------------------------------------------------------------------
    % Kilosort4 detects some spikes twice (ISIs < 0.5 ms made up 5% of spikes in 4820 Day 1).
    % Duplicates inflate the refractory-violation estimate, so remove them before computing metrics.
    param.removeDuplicateSpikes = 1;
    param.recomputeDuplicateSpikes = 1;
    % Raw waveforms cached by earlier runs were extracted with the wrong channel count (see below)
    % and must not be reused.
    param.reextractRaw = 1;
    % Sparse-unit rescue (see end of file): a unit that fails ONLY the refractory estimate is
    % relabelled "good" in a SEPARATE label file when its plain ISI-violation fraction is tiny.
    rescue_maxIsiViolFrac = 0.005;   % <= 0.5% of ISIs between 0.2 and 1.5 ms
    rescue_isiWindow_s    = [0.0002 0.0015];

    if exist(metaFile, 'file')
        if endsWith(ephysMetaDirStruct(1).name, '.ap.meta') % SpikeGLX file-naming convention
            meta = bc.dependencies.SGLX_readMeta.ReadMeta(ephysMetaDirStruct(1).name, ephysMetaDirStruct(1).folder);
            [AP, ~, SY] = bc.dependencies.SGLX_readMeta.ChannelCountsIM(meta);
            % BUG FIX 2026-09-21: nChannels is the number of channels SAVED IN THE .bin FILE, i.e. AP + sync
            % (385 for these recordings). It was set to AP (384), so every raw sample was read one channel
            % further along than the previous one. The extracted raw waveforms did not match the Kilosort
            % templates at all (median correlation 0.25, peak channel agreed in 2% of units), which
            % invalidated rawAmplitude, signalToNoiseRatio and any raw-waveform based label.
            param.nChannels = AP + SY;
            param.nSyncChannels = SY;
        end
    end

    [qMetric, unitType] = bc.qm.runAllQualityMetrics(param, spikeTimes_samples, spikeClusters, ...
    templateWaveforms, templateAmplitudes, pcFeatures, pcFeatureIdx, channelPositions, savePath);

    % (for use with another language: output a .tsv file of labels. You can then simply load this) 
    label_table = table(unitType);
    writetable(label_table, fullfile(savePath, 'templates._bc_unit_labels.tsv'), 'FileType', 'text', 'Delimiter', '\t');
    
    % ---- sparse-unit rescue, written to a separate file so the BombCell labels stay untouched --------
    % The Hill/Llobet contamination estimate assumes steady Poisson firing. MSNs fire in brief episodes
    % separated by long pauses, so a handful of short ISIs at a ~1 Hz mean rate saturates the estimate
    % and the unit is called MUA (in 4820 Day 2 the median such unit had 0.3% short ISIs but an
    % estimated contamination of 1.0).
    try
        getf = @(n) reshape(double(qMetric.(n)), [], 1);
        uIDs = unique(spikeClusters);
        nU = numel(unitType);
        isiViol = nan(nU, 1);
        fs = param.ephys_sample_rate;
        for iU = 1:min(nU, numel(uIDs))
            st = double(spikeTimes_samples(spikeClusters == uIDs(iU))) / fs;
            if numel(st) > 2
                d = diff(sort(st));
                isiViol(iU) = mean(d > rescue_isiWindow_s(1) & d < rescue_isiWindow_s(2));
            end
        end
        passOther = getf('nSpikes') >= param.minNumSpikes & ...
                    getf('percentageSpikesMissing_gaussian') <= param.maxPercSpikesMissing & ...
                    getf('presenceRatio') >= param.minPresenceRatio & ...
                    getf('rawAmplitude') >= param.minAmplitude & ...
                    getf('signalToNoiseRatio') >= param.minSNR;
        failsRPV = getf('fractionRPVs_estimatedTauR') > param.maxRPVviolations;
        unitType_rescued = unitType(:);
        rescued = unitType(:) == 2 & passOther & failsRPV & isiViol <= rescue_maxIsiViolFrac;
        unitType_rescued(rescued) = 1;
        unitType_col = unitType(:);
        phy_clusterID = uIDs(:) - 1;                      % 0-indexed Kilosort/phy cluster id of each row
        if numel(phy_clusterID) ~= nU, phy_clusterID = (0:nU-1)'; end
        resc_table = table(phy_clusterID, unitType_col, unitType_rescued, isiViol, rescued, ...
            'VariableNames', {'phy_clusterID', 'unitType', 'unitType_rescued', 'isiViolFrac', 'rescued'});
        writetable(resc_table, fullfile(savePath, 'templates._bc_unit_labels_rescued.tsv'), 'FileType', 'text', 'Delimiter', '\t');
        fprintf('Sparse-unit rescue: %d of %d MUA relabelled good (strict good = %d).\n', ...
            sum(rescued), sum(unitType(:) == 2), sum(unitType(:) == 1));
    catch ME
        warning('BombCell:rescue', 'Sparse-unit rescue failed (%s). Strict labels were written normally.', ME.message);
    end

    disp('BombCell analysis complete.');
end
