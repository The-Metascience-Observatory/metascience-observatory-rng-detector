% Regenerate S1 Data cells of PMC12002635 (PLOS Biol 2025; e3003092): S5C latencies, S8
% evidence-strength rows and the Fig 1C row. Runs in MATLAB and in GNU Octave.
%
% MATLAB's default generator (a fresh session, or rng('default')) is the Mersenne Twister seeded
% with 5489. Octave has no rng('default'), so the same state is loaded from
% mt19937_seed5489_state.txt; the first two draws are then 0.8147 and 0.9058.

if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
u = rand(182, 1);
s5c = 10*u(1:30);  s5c(2) = s5c(2) + 3;   % SFig5C "latency(n = 30)", one value +3
es1 = 0.25*u(61:121);                      % SFig8A row 23, evidence strength = 1 (61 values)
es0 = 0.195*u(123:182);                    % SFig8A row 26, evidence strength = 0, values 2-61

L = dlmread('sfig5c_latency.csv', ',', 1, 0);           % neuron, latency
E = dlmread('sfig8_evidence_strength.csv', ',', 1, 0);  % index, row23, row26, fig1c row5
tol = @(a, b) abs(a - b) <= 1e-12 * max(1, abs(a));
fprintf('first draws: %.4f %.4f\n', u(1), u(2));
fprintf('SFig5C latency:          %2d of 30 reproduced\n', nnz(tol(L(:, 2), s5c)));
fprintf('SFig8A row 23 (ES = 1):  %2d of 61 reproduced\n', nnz(tol(E(:, 2), es1)));
fprintf('SFig8A row 26 (ES = 0):  %2d of 60 reproduced (values 2-61)\n', nnz(tol(E(2:end, 3), es0)));
fprintf('Fig1C row 5 = row 26:    %2d of 61 identical\n', nnz(E(:, 4) == E(:, 3)));
n = nnz(tol(L(:, 2), s5c)) + nnz(tol(E(:, 2), es1)) + nnz(tol(E(2:end, 3), es0)) + nnz(E(:, 4) == E(:, 3));
fprintf('%d of 212 claimed cells reproduced.\n', n);
