% Export MATLAB random streams for rngdetect (run once in MATLAB, any recent release; no toolboxes).
%
%   1. In a shell:  python -m rngdetect.cli matlab-seeds > seeds.txt
%      (or use the seeds.txt written next to this script by that command)
%   2. In MATLAB, from the folder holding seeds.txt:  matlab_export_randn
%      (or from a shell:  matlab -batch matlab_export_randn)
%   3. Copy seeds.txt, manifest.txt and every *.bin written here to ~/.cache/rngdetect/matlab_export/,
%      check it (rngdetect matlab-check) and rebuild the index (rngdetect build-index).
%
% All files are little endian, one block per seed in seeds.txt order.
%
% randn.bin           rng(seed,'twister'); randn(L,1)                         float64
% rand_check.bin      rng(seed,'twister'); rand(16,1), first 20 seeds          float64
%                     (checks the export against the Python reimplementation of MATLAB's rand)
% randi.bin           for each imax in RANDI_IMAX: rng(seed,'twister'); randi(imax,RANDI_LEN,1)   uint16
% randperm.bin        for each n in RANDPERM_N:    rng(seed,'twister'); randperm(n)               uint16
% consumption.bin     first 20 seeds: rand(4,1) drawn right after randi(imax,j,1) (each imax, j=1..3)
%                     and after randperm(n) (each n), to learn how many stream words each call uses
%                     float64
% legacy_v5uniform.bin  rand('state',seed);  rand(L,1)    (MATLAB 5 generator; R2006b-and-earlier default)
% legacy_v5normal.bin   randn('state',seed); randn(L,1)
% legacy_v4uniform.bin  rand('seed',seed);   rand(L,1)    (MATLAB 4 generator)
% legacy_v4normal.bin   randn('seed',seed);  randn(L,1)   float64; a seed MATLAB rejects gives a NaN block
% manifest.txt        key=value lines: release, lengths, parameter lists, valid seeds per legacy file
L = 16000;
RANDI_IMAX = [2 3 4 5 6 7 10 100];
RANDI_LEN = 1000;
RANDPERM_N = [10 20 30 40 50 60 80 100 120 200];
N_CHECK = 20;

seeds = load('seeds.txt');
ns = numel(seeds);
nc = min(N_CHECK, ns);

% --- default generator (rng / twister) -------------------------------------------------------
fid = fopen('randn.bin', 'w', 'ieee-le');
for k = 1:ns
    rng(seeds(k), 'twister');
    fwrite(fid, randn(L, 1), 'double');
end
fclose(fid);

fid = fopen('rand_check.bin', 'w', 'ieee-le');
for k = 1:nc
    rng(seeds(k), 'twister');
    fwrite(fid, rand(16, 1), 'double');
end
fclose(fid);

fid = fopen('randi.bin', 'w', 'ieee-le');
for k = 1:ns
    for m = RANDI_IMAX
        rng(seeds(k), 'twister');
        fwrite(fid, randi(m, RANDI_LEN, 1), 'uint16');
    end
end
fclose(fid);

fid = fopen('randperm.bin', 'w', 'ieee-le');
for k = 1:ns
    for n = RANDPERM_N
        rng(seeds(k), 'twister');
        fwrite(fid, randperm(n), 'uint16');
    end
end
fclose(fid);

fid = fopen('consumption.bin', 'w', 'ieee-le');
for k = 1:nc
    for m = RANDI_IMAX
        for j = 1:3
            rng(seeds(k), 'twister');
            randi(m, j, 1);
            fwrite(fid, rand(4, 1), 'double');
        end
    end
    for n = RANDPERM_N
        rng(seeds(k), 'twister');
        randperm(n);
        fwrite(fid, rand(4, 1), 'double');
    end
end
fclose(fid);

% --- legacy generators (rand/randn with 'state' or 'seed'; switches MATLAB into legacy mode) ---
legacy = {'v5uniform', @rand,  'state';
          'v5normal',  @randn, 'state';
          'v4uniform', @rand,  'seed';
          'v4normal',  @randn, 'seed'};
legacy_ok = zeros(1, size(legacy, 1));
legacy_err = cell(1, size(legacy, 1));
ws = warning('off', 'all');            % legacy syntax warns on every call in recent releases
for i = 1:size(legacy, 1)
    f = legacy{i, 2};
    fid = fopen(['legacy_' legacy{i, 1} '.bin'], 'w', 'ieee-le');
    for k = 1:ns
        try
            f(legacy{i, 3}, seeds(k));
            x = f(L, 1);
            legacy_ok(i) = legacy_ok(i) + 1;
        catch err
            x = nan(L, 1);
            if isempty(legacy_err{i}), legacy_err{i} = err.message; end
        end
        fwrite(fid, x, 'double');
    end
    fclose(fid);
end
warning(ws);
rng('default');                        % leave legacy mode

% --- manifest --------------------------------------------------------------------------------
fid = fopen('manifest.txt', 'w');
fprintf(fid, 'release=%s\n', version);
fprintf(fid, 'n_seeds=%d\n', ns);
fprintf(fid, 'randn_length=%d\n', L);
fprintf(fid, 'n_check=%d\n', nc);
fprintf(fid, 'randi_imax=%s\n', num2str(RANDI_IMAX));
fprintf(fid, 'randi_length=%d\n', RANDI_LEN);
fprintf(fid, 'randperm_n=%s\n', num2str(RANDPERM_N));
fprintf(fid, 'legacy_length=%d\n', L);
for i = 1:size(legacy, 1)
    fprintf(fid, 'legacy_%s_valid=%d\n', legacy{i, 1}, legacy_ok(i));
    if ~isempty(legacy_err{i})
        fprintf(fid, 'legacy_%s_first_error=%s\n', legacy{i, 1}, strrep(legacy_err{i}, newline, ' '));
    end
end
fclose(fid);

fprintf('wrote %d seeds x %d draws (version %s)\n', ns, L, version);
for i = 1:size(legacy, 1)
    fprintf('legacy %s: %d of %d seeds accepted\n', legacy{i, 1}, legacy_ok(i), ns);
end
