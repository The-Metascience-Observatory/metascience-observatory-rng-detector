# PMC4106113: Table 2, patients 21–34

**Paper.** Goryawala M., et al. "A Low-Interaction Automatic 3D Liver Segmentation Method Using
Computed Tomography for Selective Internal Radiation Therapy." *BioMed Research International*
2014, Article ID 198015. [doi:10.1155/2014/198015](https://doi.org/10.1155/2014/198015) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC4106113). Received 16 Dec 2013, accepted 10 Jun 2014.

**Table.** Table 2, "Comparative results between the proposed algorithm and manual gold
standard": 34 CT scans, with columns for manual volume, average calculated volume, absolute
error, % error and Dice coefficient. The paper describes the manual volumes as the work of "a
clinical expert at Jackson North Medical Center", used as the gold standard. The calculated
volumes are described as the algorithm's output, averaged over 3 users who each initialised it.

## Finding

Rows 21–34 of four columns are reproduced exactly, all 56 cells to two decimals, by these lines
run in a fresh MATLAB session:

```matlab
rng('default')                     % MATLAB's startup state: Mersenne Twister, seed 5489
rand(350,1);                       % 350 earlier draws
manual = 750 + 1500*rand(14,1);    % "Manual segmentation volumes (mL)"
err    = -10 + 9*rand(14,1);       % "% Error"
calc   = manual .* (1 + err/100);  % "Average calculated volumes (mL)"
abserr = abs(manual - calc);       % "Absolute error (mL)"
```

- The manual volumes are uniform draws between 750 and 2,250 mL. The % errors are uniform
  draws between −10% and −1%. Both come from one stream, one block straight after the other
  (draws 351–364, then 365–378).
- The calculated volume and the absolute error follow from those two columns, using the
  unrounded draws. Rounding first would reproduce only 2 of 14 calculated volumes.
- Neither the published table nor the text says that any values were simulated.

### Published vs generated values

Table 2 of the paper, rows 21–34, with the paper's column names. "Published" is the value as printed, and "generated" is the output of the script above, rounded to two decimals. All 56 pairs are identical. The paper's sixth column, "Average Dice coefficient", is left out because no generator reproduces it (see *Not explained*).

<table>
  <thead>
    <tr>
      <th rowspan="2">Number</th>
      <th colspan="2">Manual segmentation volumes (mL)</th>
      <th colspan="2">Average calculated volumes (mL)</th>
      <th colspan="2">Absolute error (mL)</th>
      <th colspan="2">% Error</th>
    </tr>
    <tr>
      <th>published</th><th>generated</th>
      <th>published</th><th>generated</th>
      <th>published</th><th>generated</th>
      <th>published</th><th>generated</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center">21</td><td align="right">1202.18</td><td align="right">1202.18</td><td align="right">1102.57</td><td align="right">1102.57</td><td align="right">99.61</td><td align="right">99.61</td><td align="right">−8.29</td><td align="right">−8.29</td></tr>
    <tr><td align="center">22</td><td align="right">1801.65</td><td align="right">1801.65</td><td align="right">1681.30</td><td align="right">1681.30</td><td align="right">120.35</td><td align="right">120.35</td><td align="right">−6.68</td><td align="right">−6.68</td></tr>
    <tr><td align="center">23</td><td align="right">1749.51</td><td align="right">1749.51</td><td align="right">1647.10</td><td align="right">1647.10</td><td align="right">102.41</td><td align="right">102.41</td><td align="right">−5.85</td><td align="right">−5.85</td></tr>
    <tr><td align="center">24</td><td align="right">1558.69</td><td align="right">1558.69</td><td align="right">1540.53</td><td align="right">1540.53</td><td align="right">18.16</td><td align="right">18.16</td><td align="right">−1.17</td><td align="right">−1.17</td></tr>
    <tr><td align="center">25</td><td align="right">1797.16</td><td align="right">1797.16</td><td align="right">1642.74</td><td align="right">1642.74</td><td align="right">154.42</td><td align="right">154.42</td><td align="right">−8.59</td><td align="right">−8.59</td></tr>
    <tr><td align="center">26</td><td align="right">1749.79</td><td align="right">1749.79</td><td align="right">1709.54</td><td align="right">1709.54</td><td align="right">40.25</td><td align="right">40.25</td><td align="right">−2.30</td><td align="right">−2.30</td></tr>
    <tr><td align="center">27</td><td align="right">1017.20</td><td align="right">1017.20</td><td align="right">974.51</td><td align="right">974.51</td><td align="right">42.69</td><td align="right">42.69</td><td align="right">−4.20</td><td align="right">−4.20</td></tr>
    <tr><td align="center">28</td><td align="right">942.02</td><td align="right">942.02</td><td align="right">879.72</td><td align="right">879.72</td><td align="right">62.30</td><td align="right">62.30</td><td align="right">−6.61</td><td align="right">−6.61</td></tr>
    <tr><td align="center">29</td><td align="right">2248.62</td><td align="right">2248.62</td><td align="right">2062.40</td><td align="right">2062.40</td><td align="right">186.22</td><td align="right">186.22</td><td align="right">−8.28</td><td align="right">−8.28</td></tr>
    <tr><td align="center">30</td><td align="right">1006.68</td><td align="right">1006.68</td><td align="right">944.81</td><td align="right">944.81</td><td align="right">61.87</td><td align="right">61.87</td><td align="right">−6.15</td><td align="right">−6.15</td></tr>
    <tr><td align="center">31</td><td align="right">798.90</td><td align="right">798.90</td><td align="right">753.67</td><td align="right">753.67</td><td align="right">45.23</td><td align="right">45.23</td><td align="right">−5.66</td><td align="right">−5.66</td></tr>
    <tr><td align="center">32</td><td align="right">1591.80</td><td align="right">1591.80</td><td align="right">1449.90</td><td align="right">1449.90</td><td align="right">141.90</td><td align="right">141.90</td><td align="right">−8.91</td><td align="right">−8.91</td></tr>
    <tr><td align="center">33</td><td align="right">2072.80</td><td align="right">2072.80</td><td align="right">1975.49</td><td align="right">1975.49</td><td align="right">97.31</td><td align="right">97.31</td><td align="right">−4.69</td><td align="right">−4.69</td></tr>
    <tr><td align="center">34</td><td align="right">1753.76</td><td align="right">1753.76</td><td align="right">1614.09</td><td align="right">1614.09</td><td align="right">139.68</td><td align="right">139.68</td><td align="right">−7.96</td><td align="right">−7.96</td></tr>
  </tbody>
</table>

Run `python replay.py` (NumPy only) or `replay.m` (MATLAB, or GNU Octave) to regenerate the
rows and compare them cell by cell. The output is written to `compare.csv`.

## The earlier 20-dataset version

The first author's PhD dissertation describes the same algorithm and validation: M. Goryawala,
"A Novel 3-D Segmentation Algorithm for Anatomic Liver and Tumor Volume Calculations for Liver
Cancer Treatment Planning", Florida International University, defended 23 March 2012. It is at
[FIU Digital Scholarship, record 14322](https://digitalscholarship.fiu.edu/record/14322); the
DOI 10.25148/etd.fi12050223 no longer resolves.

- **The cohort.** It reports **20 datasets** ("Twenty datasets were used for testing the
  developed algorithm", Table 2.1, "Clinical Characteristics of the 20 datasets").
- **The same table.** Its **Table 6.3** ("Comparative results: proposed algorithm Ver. 3.0 vs.
  manual gold standard") is **identical, row for row, to rows 1–20 of the 2014 Table 2**. It has
  the same manual volumes, calculated volumes, absolute errors and % errors
  (`dissertation_2012_table6_3.csv`, compared in `checks.py`). It reports an average absolute
  error of 72.39 ± 61.46 mL, the figure the 2014 text repeats as 72.38 ± 61.46.
- **No added rows and no Dice.** The dissertation has **no rows 21–34**, and no Dice coefficient
  anywhere in it.
- **What the 2014 paper changes.** The paper was received 16 Dec 2013. It adds 14 patients, all
  reproduced by the generator, and a Dice column for all 34 rows. It keeps the dissertation's
  description of the scans ("132–377 slices", "0.54 to 0.97 mm" pixels) unchanged for 34 scans.

## Supporting observations (`python checks.py`)

1. **The text's error figure matches rows 1–20 only.**
   - The text reports "an average volumetric error of 72.38 ± 61.46 mL". The mean and sample SD
     of the absolute error over **rows 1–20** are 72.3855 ± 61.4622. Over all 34 rows they are
     81.18 ± 57.36, and over rows 21–34 they are 93.74 ± 50.41.
   - The % error figure ("2.78 ± 4.39%") and the abstract's "accuracy of 97.22%" (100 − 2.78)
     match the **signed** mean over all 34 rows. The text calls it the absolute percentage
     error, but the mean absolute % error over 34 rows is 4.42 ± 2.67.
2. **Rows 1–20 look like averages of three users; rows 21–34 do not.**
   - Three users initialised the algorithm on each scan, and the table reports the average.
     Three volumes in whole mL average to a value ending in .00, .33 or .67.
   - That holds for **20 of 20** calculated volumes in rows 1–20, and for **1 of 14** in rows
     21–34.
3. **Sign of the error.** Rows 1–20 have 10 negative and 10 positive % errors (−9.21 to +4.73).
   Rows 21–34 are all negative (−8.91 to −1.17), as `−10 + 9*rand` gives.

## Not explained

- **Rows 1–20 of every column.** No indexed seed or generator reproduces them, at any offset
  (`rngdetect`: 1,104 seeds × 24 generator families).
- **The Dice column.** Its values have two decimals and only six distinct values (0.90–0.95),
  which is too coarse to tie to a generator. No offset in the first 19,000 draws of the
  seed-5489 stream fits it, either as an affine map with rounding or as `randi`.
- **The 350 earlier draws.** What they were used for is unknown. They may be other analyses run
  in the same MATLAB session.

## Open checks

- Ask the authors and the journal for the source of patients 21–34 and of the Dice values.
- The 2014 paper also reports user-independence statistics: ANOVA P = 0.20, consistency
  P = 0.55, and Fleiss' kappa 0.77 ± 0.06. The dissertation's ANOVA for the same algorithm
  version (Table 6.12) used 20 datasets (error df 57, P = 0.33) and reports no kappa. Check
  whether the 2014 figures could come from 34 datasets.

## Status

- Detected by the `rngdetect` Europe PMC table screen (2026-11-08) with 89 + 69 bits of evidence,
  then reproduced independently with plain NumPy and with Octave.
- Reviewer verdict: *pending*.
- This folder documents a reproducible numerical match. It does not establish how or why the
  values entered the paper.
