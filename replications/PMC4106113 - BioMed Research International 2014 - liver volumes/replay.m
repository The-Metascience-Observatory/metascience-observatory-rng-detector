% Regenerate rows 21-34 of Table 2 in PMC4106113 (BioMed Res Int 2014, 198015).
% Runs in MATLAB and in GNU Octave.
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
first = rand(1, 2);  % check: 0.8147 0.9058 (counted among the 350 earlier draws)
rand(348, 1);                          % the rest of the 350 earlier draws, discarded
manual = 750 + 1500*rand(14, 1);       % "Manual segmentation volumes (mL)", patients 21-34
err    = -10 + 9*rand(14, 1);          % "% Error"
calc   = manual .* (1 + err/100);      % "Average calculated volumes (mL)"
abserr = abs(manual - calc);           % "Absolute error (mL)"

P = dlmread('table2.csv', ',', 1, 0);  % number, manual, calc, abs err, % err, dice
P = P(21:34, :);
printf_ = @(varargin) fprintf(varargin{:});
printf_('first draws: %.4f %.4f\n\n', first);
printf_('%3s | %21s | %21s | %17s | %15s\n', '#', 'manual (pub / gen)', 'calc (pub / gen)', ...
        'abs err (pub / gen)', '% err (pub / gen)');
for i = 1:14
  printf_('%3d | %10.2f %10.2f | %10.2f %10.2f | %8.2f %8.2f | %7.2f %7.2f\n', P(i, 1), ...
          P(i, 2), manual(i), P(i, 3), calc(i), P(i, 4), abserr(i), P(i, 5), err(i));
end
ok = round(100*[manual calc abserr err]) == round(100*P(:, 2:5));
printf_('\n%d of %d published cells reproduced exactly at 2 decimals.\n', nnz(ok), numel(ok));
