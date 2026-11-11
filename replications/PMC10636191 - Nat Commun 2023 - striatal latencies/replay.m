% Regenerate the "MSN Invididual Neuron" latencies of Supplementary Fig. 5g in PMC10636191
% (Nat Commun 2023; 14: 7231). Runs in MATLAB and in GNU Octave.
%
% MATLAB's default generator (a fresh session, or rng('default')) is the Mersenne Twister seeded
% with 5489. Octave has no rng('default'), so the same Mersenne Twister state is loaded from
% mt19937_seed5489_state.txt (624 state words plus the position word, as Octave expects); the first
% two draws are then 0.8147 and 0.9058, MATLAB's well-known first values.

if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
u = rand(924, 1);
gen = nan(183, 1);
gen(1:23)   = 1 + 499*u(1:23);       % data rows 0-22,   draws 0-22
gen(24:47)  = 1 + 149*u(541:564);    % data rows 23-46,  draws 540-563
gen(68:99)  = 1 + 149*u(585:616);    % data rows 67-98,  draws 584-615 (rows 47-66 not identified)
gen(100:183)= 1 + 79*u(841:924);     % data rows 99-182, draws 840-923

fid = fopen('suppl_fig5g.csv'); fgetl(fid); msn = [];
while true
  l = fgetl(fid); if ~ischar(l), break; end
  f = strsplit(l, ',', 'CollapseDelimiters', false); if numel(f) >= 6 && ~isempty(f{6}), msn(end+1, 1) = str2double(f{6}); end
end
fclose(fid);

fprintf('first draws: %.4f %.4f\n', u(1), u(2));
claimed = ~isnan(gen);
ok = claimed & abs(msn - gen) <= 1e-9 * max(1, abs(msn));
fprintf('max |published - generated| = %.2g\n', max(abs(msn(claimed) - gen(claimed))));
fprintf('%d of %d claimed cells reproduced (%d values in the column).\n', nnz(ok), nnz(claimed), numel(msn));
