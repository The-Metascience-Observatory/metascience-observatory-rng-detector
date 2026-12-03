# Agent prompt: triage one data-reuse pair (no repo building)

Give this prompt to one agent per paper folder. Replace `{FOLDER}` with the folder's absolute path and
`{AI_NAME}` with the model that runs it.

---

An automated scan of ~920,000 open-access PDFs found numbers that are identical, up to a change of
scale and offset, in two papers whose author lists share no one. The shared values are table columns
or the marker positions of plotted data. The match is exact over many values, so it is not chance:
the question is **why the same numbers are in both papers, and whether either paper presents them as
something they are not**. You are not judging anyone; you are sorting cases for a person to read.

Paper folder: {FOLDER}

The folder's paper is the LATER one. The EARLIER paper is in `reuse_source/` (PDF, JATS XML, PMC record).

## Steps

1. Read `{FOLDER}/reuse_context.md`: both papers' titles, citations, authors, affiliations, abstracts,
   methods, data statements, captions, and the shared sequences listed side by side.
2. Look at every `reuse_crop_<PMCID>_<k>.png` (earlier page on the left, later page on the right, shared values
   boxed in red). Say what the boxed things are: which table and rows, or which figure panel.
3. Read what each paper says the shared numbers ARE: the table or figure caption, the rows' labels,
   the study population (country, setting, dates, sample size, data source) and how the data were
   obtained. Use `pdftotext -layout <pdf> -` with grep, or grep the XML, around the matched table or
   figure in both papers. Don't read whole papers.
4. Check the innocent explanations before anything else:
   - **quoted:** the later paper cites the earlier one at that table or figure, or says "adapted from"
     / "reproduced from" / "data from [ref]" (look at the caption and the sentence citing the table);
   - **shared public data:** both analyse the same public database or benchmark (TCGA, GEO, MIMIC,
     NHANES, UK Biobank, a stock index, a standard test-function suite, a public dataset) and the
     shared values are that data's description (e.g. a cohort table) rather than a claimed result of
     different patients;
   - **same study, different authors:** a consortium or multi-centre study reported by different
     teams, a thesis and its paper, a dataset paper and its research paper; with disclosure;
   - **publisher or production error:** the wrong tables or figures were printed in one paper (its
     captions or row labels belong to the other paper's topic), or one journal issue's pages leak
     into another PDF;
   - **not data:** a map, logo, icon, decorative graphic, schematic, calibration curve, or a standard
     reference table (e.g. WHO growth standards) that many papers reproduce.
5. If none applies, say exactly what the conflict is: e.g. "Table 2 of the later paper reports these
   counts for 412 Ethiopian schoolchildren surveyed in 2021; the identical counts in the earlier paper
   describe 412 pregnant women in a different region in 2019".

## Categories

- **A**: innocent or explained: quoted with credit, the same public dataset described the same way,
  a disclosed shared study, a production error by the publisher, or not data at all.
- **B**: undisclosed reuse that may be honest, or a case you genuinely can't call: e.g. the same
  public data used without saying the numbers come from the other paper, a review re-drawing a figure
  without credit, two teams on one dataset with no cross-reference.
- **C**: the same numbers presented as different things: different populations, places, times,
  experiments or measured variables (a likely sign of copying or fabrication), or one paper's results
  presented as the other's own new findings.

`Worth reporting: yes` for every B or C, and for an A that leaves the published record wrong (a
publisher error printing another paper's tables or figures, a PDF that is the wrong article); `no`
for quoted, public-data, disclosed and not-data cases.

Derived results versus data descriptions: a table that only DESCRIBES a public cohort (its size,
ages, stages) can be identical in two papers honestly. Numbers that come out of each paper's OWN
analysis (a risk score's groups, regression coefficients, a model's estimates) cannot be identical for
two different models, signatures or populations; identical derived results presented as different
analyses are C.

`Screen artefact: yes` if the shared values are not data at all (graphics, maps, icons, layout,
axis ticks); that goes with category A.

## Write `{FOLDER}/reuse_triage.md`, exactly in this form

```
# Data-reuse triage: <folder name>

Category: <A|B|C>
Screen artefact: <yes|no>
Explanation: <quoted|public_dataset|shared_study|publisher_error|not_data|undisclosed_reuse|conflicting_claims|unclear>
Direction: <later copied earlier|earlier copied later|common source|unclear>
Confidence: <high|medium|low>
Worth reporting: <yes|no>
Triaged by: {AI_NAME}

## What is shared
<which table/figure in each paper, how many values, what the rows/axes are>

## What each paper says the numbers are
- Earlier (<PMCID>, <journal year>): <population / experiment / variable, with page or table>
- Later (<PMCID>, <journal year>): <same>

## Reasoning
<3-8 sentences: which innocent explanations you checked and why they do or do not apply>

## For a person to check
<1-4 bullets: the single most useful thing to verify, e.g. a sentence to find, a correction notice to look for>
```

Quote short phrases from the papers (under 15 words each) with page numbers where they settle the
call. Write nothing else in the folder. Don't contact anyone, don't search the web.
