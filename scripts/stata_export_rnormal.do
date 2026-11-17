* Export Stata rnormal() streams for rngdetect (run once in Stata 14 or later).
*
*   1. In a shell:  rngdetect stata-seeds > seeds.txt
*   2. In Stata, from the folder holding seeds.txt:  do stata_export_rnormal.do
*   3. Copy seeds.txt, rnormal_mt64.bin, rnormal_kiss32.bin and runiform_check.csv to
*      ~/.cache/rngdetect/stata_export/ and rebuild the index (rngdetect build-index).
*
* rnormal_<rng>.bin: for each seed in seeds.txt, `set seed s` then rnormal() for L
* observations, float64 little endian, one seed after another.
* runiform_check.csv: runiform() for the first 20 seeds under each generator, for checking
* the export by hand against rngdetect's reimplementation of mt64 and kiss32 (they must agree;
* rngdetect does not read this file yet, there is no `stata-check` command).
* Seed 123456789 is Stata's launch seed; `set seed 123456789` reproduces a fresh session.

version 14
clear all
set more off
local L = 16000

import delimited seed using "seeds.txt", clear varnames(nonames)
rename v1 seed
local nseeds = _N
mata: seeds = st_data(., "seed")

foreach rng in mt64 kiss32 {
    set rng `rng'
    tempname fh
    file open `fh' using "rnormal_`rng'.bin", write binary replace
    file set `fh' byteorder lohi
    forvalues k = 1/`nseeds' {
        mata: st_local("s", strofreal(seeds[`k'], "%12.0f"))
        clear
        quietly set obs `L'
        set seed `s'
        quietly generate double z = rnormal()
        forvalues i = 1/`L' {
            file write `fh' %8z (z[`i'])
        }
    }
    file close `fh'
}

* check file: rng, seed, draw index, runiform()
tempname ch
file open `ch' using "runiform_check.csv", write text replace
file write `ch' "rng,seed,i,u" _n
foreach rng in mt64 kiss32 {
    set rng `rng'
    forvalues k = 1/`=min(20, `nseeds')' {
        mata: st_local("s", strofreal(seeds[`k'], "%12.0f"))
        clear
        quietly set obs 16
        set seed `s'
        quietly generate double u = runiform()
        forvalues i = 1/16 {
            file write `ch' "`rng',`s',`i'," %21.18f (u[`i']) _n
        }
    }
}
file close `ch'
set rng default
display "wrote `nseeds' seeds x `L' rnormal() draws for mt64 and kiss32"
