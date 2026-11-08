% Export MATLAB randn streams for rngdetect (run once in MATLAB, any recent release).
%
%   1. In a shell:  python -m rngdetect.cli matlab-seeds > seeds.txt
%      (or use the seeds.txt written next to this script by that command)
%   2. In MATLAB, from the folder holding seeds.txt:  matlab_export_randn
%   3. Copy seeds.txt, randn.bin and rand_check.bin to ~/.cache/rngdetect/matlab_export/
%      and rebuild the index (rngdetect build-index).
%
% randn.bin: for each seed in seeds.txt, rng(seed,'twister'); randn(L,1), float64 little endian.
% rand_check.bin: rng(seed,'twister'); rand(16,1) for the first 20 seeds, used to check the
% export against the Python reimplementation of MATLAB's rand.
L = 16000;
seeds = load('seeds.txt');
fid = fopen('randn.bin', 'w', 'ieee-le');
for k = 1:numel(seeds)
    rng(seeds(k), 'twister');
    fwrite(fid, randn(L, 1), 'double');
end
fclose(fid);
fid = fopen('rand_check.bin', 'w', 'ieee-le');
for k = 1:min(20, numel(seeds))
    rng(seeds(k), 'twister');
    fwrite(fid, rand(16, 1), 'double');
end
fclose(fid);
fprintf('wrote %d seeds x %d draws (version %s)\n', numel(seeds), L, version);
