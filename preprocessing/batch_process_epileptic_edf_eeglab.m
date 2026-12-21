function batch_process_epileptic_edf_eeglab(eeglabDir, inputDir, outputDir)
% Batch-process all EDF files under three-center epileptic EEG data.
%
% Pipeline:
% 1) identify/map 19 target channels and add EEGLAB channel locations
% 2) remove all non-target channels
% 3) filter: 0.1 Hz high-pass, 70 Hz low-pass, 50 Hz notch
% 4) resample to 500 Hz
% 5) save four reference variants per patient:
%    a) raw19    - original 19-channel (no re-reference)
%    b) avg_ref  - average reference
%    c) long_bip - longitudinal bipolar (18 channels)
%    d) tran_bip - transverse bipolar (18 channels)
% (Steps 6-8 ICA / ICLabel / removal are temporarily disabled)

lookupFile = fullfile(eeglabDir, 'plugins', 'dipfit', ...
    'standard_BEM', 'elec', 'standard_1005.elc');

targetLabels = {'Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2', ...
    'F7','F8','T3','T4','T5','T6','Fz','Cz','Pz'};

% Longitudinal bipolar pairs (18 channels)
longPairs = {
    'Fp1','F7';
    'F7','T3';
    'T3','T5';
    'T5','O1';
    'Fp1','F3';
    'F3','C3';
    'C3','P3';
    'P3','O1';
    'Fz','Cz';
    'Cz','Pz';
    'Fp2','F4';
    'F4','C4';
    'C4','P4';
    'P4','O2';
    'Fp2','F8';
    'F8','T4';
    'T4','T6';
    'T6','O2'};

% Transverse bipolar pairs (18 channels)
tranPairs = {
    'F7','Fp1';
    'Fp1','Fp2';
    'Fp2','F8';
    'F7','F3';  'F3','Fz';  'Fz','F4';  'F4','F8';
    'T3','C3';  'C3','Cz';  'Cz','C4';  'C4','T4';
    'T5','P3';  'P3','Pz';  'Pz','P4';  'P4','T6';
    'T5','O1';
    'O1','O2';
    'O2','T6'};

validate_paths(eeglabDir, inputDir, outputDir, lookupFile);

addpath(eeglabDir);
evalc('eeglab nogui');

edfFiles = find_edf_files(inputDir);
logFile = fullfile(outputDir, ['edf_batch_process_log_' datestr(now, 'yyyymmdd_HHMMSS') '.txt']);
fid = fopen(logFile, 'w');
if fid < 0
    error('Cannot create log file: %s', logFile);
end
cleanupObj = onCleanup(@() fclose(fid)); %#ok<NASGU>

fprintf(fid, 'Batch started: %s\n', datestr(now));
fprintf(fid, 'Input: %s\nOutput: %s\nFiles found: %d\n\n', inputDir, outputDir, numel(edfFiles));

fprintf('EDF batch processing\n');
fprintf('Files found: %d\n', numel(edfFiles));
fprintf('Log: %s\n\n', logFile);

for iFile = 1:numel(edfFiles)
    edfPath = fullfile(edfFiles(iFile).folder, edfFiles(iFile).name);
    relPath = relative_path(edfPath, inputDir);
    [relFolder, baseName, ~] = fileparts(relPath);
    outFolder = fullfile(outputDir, relFolder);

    outSet_raw  = fullfile(outFolder, [baseName '_raw19.set']);
    outSet_avg  = fullfile(outFolder, [baseName '_avg_ref.set']);
    outSet_lbip = fullfile(outFolder, [baseName '_long_bip.set']);
    outSet_tbip = fullfile(outFolder, [baseName '_tran_bip.set']);

    fprintf('[%d/%d] %s\n', iFile, numel(edfFiles), relPath);
    fprintf(fid, '\n===== File %d/%d =====\n%s\n', iFile, numel(edfFiles), edfPath);

    if exist(outSet_raw, 'file') || exist(outSet_avg, 'file') || ...
            exist(outSet_lbip, 'file') || exist(outSet_tbip, 'file')
        msg = sprintf('Output exists, skipped to avoid overwrite: %s_*', baseName);
        fprintf('  SKIP: output exists\n\n');
        log_event(fid, 'SKIP', msg);
        continue;
    end

    currentStep = 'not started';
    try
        if ~exist(outFolder, 'dir')
            mkdir(outFolder);
        end

        currentStep = '1 电极定位';
        step_title(1, '电极定位');
        log_step(fid, relPath, '1 电极定位', 'START', '');
        EEG = run_quietly(@() pop_fileio(edfPath, 'dataformat', 'edf'));
        if numel(EEG) > 1
            EEG = EEG(1);
            log_event(fid, 'INFO', 'EDF returned multiple datasets; using the first dataset.');
        end
        [EEG, matchedInfo] = map_target_channels(EEG, targetLabels);
        targetIdx = cell2mat(matchedInfo(:, 3)');
        EEG = run_quietly(@() pop_chanedit(EEG, 'lookup', lookupFile));
        EEG = eeg_checkset(EEG);
        log_matches(fid, matchedInfo);
        log_step(fid, relPath, '1 电极定位', 'DONE', '19 target channels mapped and channel locations loaded.');
        step_done();

        currentStep = '2 剔除无关导联';
        step_title(2, '剔除无关导联');
        log_step(fid, relPath, '2 剔除无关导联', 'START', '');
        EEG = run_quietly(@() pop_select(EEG, 'channel', targetIdx));
        EEG = eeg_checkset(EEG);
        log_step(fid, relPath, '2 剔除无关导联', 'DONE', sprintf('Kept channels: %s', strjoin(targetLabels, ', ')));
        step_done();

        currentStep = '3 滤波';
        step_title(3, '滤波');
        log_step(fid, relPath, '3 滤波', 'START', '0.1 Hz high-pass');
        EEG = apply_filter(EEG, 0.1, []);
        log_step(fid, relPath, '3a 0.1 Hz 滤波', 'DONE', '');
        EEG = apply_filter(EEG, [], 70);
        log_step(fid, relPath, '3b 70 Hz 滤波', 'DONE', '');
        EEG = apply_notch(EEG, 49, 51);
        log_step(fid, relPath, '3c 50 Hz 陷波', 'DONE', '49-51 Hz notch.');
        EEG = eeg_checkset(EEG);
        step_done();

        currentStep = '4 重采样';
        step_title(4, '重采样到 500 Hz');
        log_step(fid, relPath, '4 重采样', 'START', 'Resample to 500 Hz');
        EEG = run_quietly(@() pop_resample(EEG, 500));
        EEG = eeg_checkset(EEG);
        log_step(fid, relPath, '4 重采样', 'DONE', 'Resampled to 500 Hz.');
        step_done();

        currentStep = '5 多参考导出';
        step_title(5, '多参考导出');

        % 5a) raw19: original 19 channels, no re-reference
        log_step(fid, relPath, '5a raw19', 'START', 'No re-reference');
        save_eeg_variant(EEG, [baseName '_raw19'], outFolder);
        log_step(fid, relPath, '5a raw19', 'DONE', outSet_raw);

        % 5b) average reference
        log_step(fid, relPath, '5b avg_ref', 'START', 'Average reference');
        EEG_avg = run_quietly(@() pop_reref(EEG, []));
        EEG_avg = eeg_checkset(EEG_avg);
        save_eeg_variant(EEG_avg, [baseName '_avg_ref'], outFolder);
        log_step(fid, relPath, '5b avg_ref', 'DONE', outSet_avg);

        % 5c) longitudinal bipolar (18 channels)
        log_step(fid, relPath, '5c long_bip', 'START', 'Longitudinal bipolar 18 ch');
        EEG_lbip = compute_bipolar(EEG, longPairs);
        save_eeg_variant(EEG_lbip, [baseName '_long_bip'], outFolder);
        log_step(fid, relPath, '5c long_bip', 'DONE', outSet_lbip);

        % 5d) transverse bipolar (18 channels)
        log_step(fid, relPath, '5d tran_bip', 'START', 'Transverse bipolar 18 ch');
        EEG_tbip = compute_bipolar(EEG, tranPairs);
        save_eeg_variant(EEG_tbip, [baseName '_tran_bip'], outFolder);
        log_step(fid, relPath, '5d tran_bip', 'DONE', outSet_tbip);

        step_done();

        % % 6) run ICA
        % currentStep = '6 跑 ICA';
        % step_title(6, '跑 ICA');
        % log_step(fid, relPath, '6 跑 ICA', 'START', '');
        % EEG = run_quietly(@() pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'interrupt', 'off'));
        % EEG = eeg_checkset(EEG);
        % log_step(fid, relPath, '6 跑 ICA', 'DONE', 'ICA completed.');
        % step_done();

        % % 7) ICLabel automatic labeling
        % currentStep = '7 ICLabel 自动标注';
        % step_title(7, 'ICLabel 自动标注');
        % log_step(fid, relPath, '7 ICLabel 自动标注', 'START', '');
        % EEG = run_quietly(@() pop_iclabel(EEG, 'default'));
        % EEG = eeg_checkset(EEG);
        % log_step(fid, relPath, '7 ICLabel 自动标注', 'DONE', 'ICLabel completed.');
        % step_done();

        % % 8) remove artifact ICs
        % currentStep = '8 剔除伪迹成分';
        % step_title(8, '剔除伪迹成分');
        % log_step(fid, relPath, '8 剔除伪迹成分', 'START', 'Eye > 0.8, Muscle > 0.8, Heart > 0.9');
        % classifications = EEG.etc.ic_classification.ICLabel.classifications;
        % eyeIdx = find(classifications(:, 3) > 0.8);
        % muscleIdx = find(classifications(:, 2) > 0.8);
        % heartIdx = find(classifications(:, 4) > 0.9);
        % rejectIdx = unique([eyeIdx; muscleIdx; heartIdx]);
        % log_event(fid, 'INFO', sprintf('ICLabel 剔除成分: %s', mat2str(rejectIdx(:).')));
        % if ~isempty(rejectIdx)
        %     EEG = run_quietly(@() pop_subcomp(EEG, rejectIdx, 0));
        %     EEG = eeg_checkset(EEG);
        % end
        % log_step(fid, relPath, '8 剔除伪迹成分', 'DONE', sprintf('Rejected ICs: %s', mat2str(rejectIdx(:).')));
        % step_done();

        fprintf('  SAVED (4 variants)\n\n');
        log_event(fid, 'SUCCESS', sprintf('Saved 4 variants: %s_raw19 / _avg_ref / _long_bip / _tran_bip', baseName));
    catch ME
        fprintf('  ERROR: %s\n\n', ME.message);
        log_step(fid, relPath, currentStep, 'FAILED', ME.message);
        log_event(fid, 'ERROR', ME.message);
        for iStack = 1:numel(ME.stack)
            fprintf(fid, '  at %s:%d\n', ME.stack(iStack).name, ME.stack(iStack).line);
        end
    end
end

fprintf(fid, '\nBatch finished: %s\n', datestr(now));
fprintf('Done. Log saved to %s\n', logFile);
end

% -------------------------------------------------------------------------
function save_eeg_variant(EEG, setName, outFolder)
EEG.setname = setName;
EEG.filename = [setName '.set'];
EEG.filepath = outFolder;
run_quietly(@() pop_saveset(EEG, 'filename', EEG.filename, ...
    'filepath', outFolder, 'savemode', 'twofiles'));
end

% -------------------------------------------------------------------------
function EEGbip = compute_bipolar(EEG, pairs)
nPairs = size(pairs, 1);
labels = {EEG.chanlocs.labels};

origSize = size(EEG.data);
newData = zeros([nPairs origSize(2:end)]);

for i = 1:nPairs
    aIdx = find(strcmpi(labels, pairs{i,1}), 1);
    cIdx = find(strcmpi(labels, pairs{i,2}), 1);
    if isempty(aIdx) || isempty(cIdx)
        error('Bipolar pair channel not found: %s - %s', pairs{i,1}, pairs{i,2});
    end
    if ndims(EEG.data) == 2
        newData(i, :) = EEG.data(aIdx, :) - EEG.data(cIdx, :);
    else
        newData(i, :, :) = EEG.data(aIdx, :, :) - EEG.data(cIdx, :, :);
    end
end

EEGbip = EEG;
EEGbip.data = newData;
EEGbip.nbchan = nPairs;

coordFlds = {'X','Y','Z','theta','radius','sph_theta','sph_phi','sph_radius'};
newChanlocs = EEG.chanlocs(1:nPairs);  % pre-allocate with correct struct fields
for i = 1:nPairs
    aIdx = find(strcmpi(labels, pairs{i,1}), 1);
    cIdx = find(strcmpi(labels, pairs{i,2}), 1);
    newChanlocs(i) = EEG.chanlocs(aIdx);
    newChanlocs(i).labels = [pairs{i,1} '-' pairs{i,2}];
    newChanlocs(i).type = 'EEG';
    for f = 1:numel(coordFlds)
        fn = coordFlds{f};
        if isfield(EEG.chanlocs, fn)
            va = EEG.chanlocs(aIdx).(fn);
            vc = EEG.chanlocs(cIdx).(fn);
            if isnumeric(va) && isnumeric(vc) && ~isempty(va) && ~isempty(vc) ...
                    && ~any(isnan(va)) && ~any(isnan(vc))
                newChanlocs(i).(fn) = (va + vc) / 2;
            end
        end
    end
end
EEGbip.chanlocs = newChanlocs;
EEGbip = eeg_checkset(EEGbip);
end

% -------------------------------------------------------------------------
function validate_paths(eeglabDir, inputDir, outputDir, lookupFile)
if ~exist(eeglabDir, 'dir')
    error('EEGLAB directory not found: %s', eeglabDir);
end
if ~exist(inputDir, 'dir')
    error('Input EDF directory not found: %s', inputDir);
end
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end
if ~exist(lookupFile, 'file')
    error('EEGLAB channel lookup file not found: %s', lookupFile);
end
end

function edfFiles = find_edf_files(inputDir)
edfFiles = [dir(fullfile(inputDir, '**', '*.edf')); ...
    dir(fullfile(inputDir, '**', '*.EDF'))];
if isempty(edfFiles)
    error('No EDF files found under: %s', inputDir);
end

fullNames = arrayfun(@(x) fullfile(x.folder, x.name), edfFiles, 'UniformOutput', false);
[~, uniqueIdx] = unique(fullNames, 'stable');
edfFiles = edfFiles(uniqueIdx);
end

function relPath = relative_path(filePath, rootDir)
rootDir = char(rootDir);
filePath = char(filePath);
if rootDir(end) == filesep
    prefix = rootDir;
else
    prefix = [rootDir filesep];
end
if strncmp(filePath, prefix, numel(prefix))
    relPath = filePath(numel(prefix) + 1:end);
else
    relPath = filePath;
end
end

function [EEG, matchedInfo] = map_target_channels(EEG, targetLabels)
originalLabels = {EEG.chanlocs.labels};
usedIdx = false(1, numel(originalLabels));
matchedInfo = cell(numel(targetLabels), 3);

for iTarget = 1:numel(targetLabels)
    target = targetLabels{iTarget};
    idx = find_matching_channel(originalLabels, target, usedIdx);
    if isempty(idx)
        error('Missing target channel after fuzzy matching: %s', target);
    end

    usedIdx(idx) = true;
    matchedInfo{iTarget, 1} = target;
    matchedInfo{iTarget, 2} = originalLabels{idx};
    matchedInfo{iTarget, 3} = idx;
    EEG.chanlocs(idx).labels = target;
end
end

function idx = find_matching_channel(labels, target, usedIdx)
idx = [];
targetUpper = upper(target);
aliases = channel_aliases(targetUpper);

% First pass: exact normalized token, e.g. "EEG F3-REF" contains token "F3".
for iLabel = 1:numel(labels)
    if usedIdx(iLabel)
        continue;
    end
    tokens = regexp(upper(labels{iLabel}), '[A-Z]+[0-9Z]*', 'match');
    if any(ismember(tokens, aliases))
        idx = iLabel;
        return;
    end
end

% Second pass: bounded text match after common separators.
for iAlias = 1:numel(aliases)
    pattern = ['(^|[^A-Z0-9])' regexptranslate('escape', aliases{iAlias}) '([^A-Z0-9]|$)'];
    for iLabel = 1:numel(labels)
        if usedIdx(iLabel)
            continue;
        end
        if ~isempty(regexp(upper(labels{iLabel}), pattern, 'once'))
            idx = iLabel;
            return;
        end
    end
end

% Final pass: permissive substring match, as requested for labels containing F3, C3, etc.
for iLabel = 1:numel(labels)
    if usedIdx(iLabel)
        continue;
    end
    compactLabel = regexprep(upper(labels{iLabel}), '[^A-Z0-9]', '');
    if any(cellfun(@(x) contains(compactLabel, x), aliases))
        idx = iLabel;
        return;
    end
end
end

function aliases = channel_aliases(targetUpper)
aliases = {targetUpper};
if strcmp(targetUpper, 'O2')
    aliases = {'O2', '02'};
elseif strcmp(targetUpper, 'FP1')
    aliases = {'FP1', 'FPI'};
end
end

function EEG = apply_filter(EEG, locutoff, hicutoff)
if exist('pop_eegfiltnew', 'file') == 2
    if isempty(locutoff)
        EEG = run_quietly(@() pop_eegfiltnew(EEG, 'hicutoff', hicutoff));
    elseif isempty(hicutoff)
        EEG = run_quietly(@() pop_eegfiltnew(EEG, 'locutoff', locutoff));
    else
        EEG = run_quietly(@() pop_eegfiltnew(EEG, 'locutoff', locutoff, 'hicutoff', hicutoff));
    end
else
    lowEdge = 0;
    highEdge = 0;
    if ~isempty(locutoff)
        lowEdge = locutoff;
    end
    if ~isempty(hicutoff)
        highEdge = hicutoff;
    end
    EEG = run_quietly(@() pop_eegfilt(EEG, lowEdge, highEdge));
end
end

function EEG = apply_notch(EEG, lowEdge, highEdge)
if exist('pop_eegfiltnew', 'file') == 2
    EEG = run_quietly(@() pop_eegfiltnew(EEG, 'locutoff', lowEdge, ...
        'hicutoff', highEdge, 'revfilt', 1));
else
    EEG = run_quietly(@() pop_eegfilt(EEG, lowEdge, highEdge, [], 1));
end
end

function varargout = run_quietly(funHandle)
if nargout == 0
    evalc('funHandle();');
else
    evalc('[varargout{1:nargout}] = funHandle();');
end
end

function step_title(stepNo, titleText)
fprintf('  Step %d/5: %s ... ', stepNo, titleText);
end

function step_done()
fprintf('done\n');
end

function log_step(fid, relPath, stepName, status, message)
fprintf(fid, '[%s] %s | %s | %s', datestr(now, 'yyyy-mm-dd HH:MM:SS'), relPath, stepName, status);
if ~isempty(message)
    fprintf(fid, ' | %s', message);
end
fprintf(fid, '\n');
end

function log_event(fid, level, message)
fprintf(fid, '[%s] %s | %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'), level, message);
end

function log_matches(fid, matchedInfo)
fprintf(fid, 'Channel mapping:\n');
for i = 1:size(matchedInfo, 1)
    fprintf(fid, '  %s <= %s (original index %d)\n', ...
        matchedInfo{i, 1}, matchedInfo{i, 2}, matchedInfo{i, 3});
end
end
