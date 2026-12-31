# Testing alternative explanations for a match

An exact match can arise when a simulation adds noise to a common response.
Two separate questions matter. Does that model reproduce the data? Does the
paper identify the particular panel as simulated? A methods paragraph about
another panel can guide a review without settling either question.

`python -m rngdetect.defend` evaluates predictions chosen by a reviewer. It
reads local files, writes its report to standard output and leaves the detector,
triage and paper folders unchanged.

## Try it on synthetic data

Run this in a scratch directory with `rngdetect` installed. Each row has 60
samples. We specify the draw array and two rows, then ask the probe to find
the delays of the other channels.

```python
import json
from pathlib import Path
import numpy as np
from rngdetect.defend import residual_probe

draws = np.random.default_rng(1).standard_normal((4, 60))
observed = 0.1 + 0.01 * draws
wave = np.arange(60) / 100
observed[1] += wave
observed[2, 9:] += wave[:-9]
result = residual_probe(observed, draws, calibration=0, template=1)
assert result["delayed"] == [{"row": 2, "lag": 9}]
assert result["flat"] == [3]
facts = {"unexplained": len(result["unexplained"]), "copies": len(result["delayed"])}
Path("facts.json").write_text(json.dumps(facts), encoding="utf8")
```

Save the following as `plan.json`.

```json
{
  "target": "Example panel A",
  "checks": {
    "fit": {"scope":"target", "metric":"unexplained", "op":"==", "expect":0, "label":"All remaining rows accounted for"},
    "pulse": {"scope":"target", "metric":"copies", "op":">=", "expect":1, "label":"At least one delayed copy"},
    "link": {"scope":"target", "metric":"verified_link", "op":"==", "expect":true, "label":"Reviewer verified panel-specific disclosure"}
  },
  "hypotheses": {
    "Shared response with additive noise": {"require":["fit", "pulse"]},
    "Explicitly disclosed for panel A": {"require":["link"], "follow_up":"Check the caption and methods."}
  }
}
```

```sh
python -m rngdetect.defend plan.json --facts facts.json
python -m rngdetect.defend plan.json --facts facts.json --json
```

The first prediction set is `consistent`. Disclosure stays `unresolved` because
the reviewer has not supplied `verified_link`. Omit unknown facts. Set a Boolean
to false only with evidence against the prediction. For a negative control,
omit the assertions and add 0.01 to the last sample of row 2 before calling
the probe. The first model becomes `inconsistent`.

## Evidence and limits

- Each hypothesis requires a nonempty list of target metrics. Every required
  check must pass. A failed check takes precedence over missing values. Use
  finite numbers with `==`, `<`, `<=`, `>` or `>=`, or Booleans with `==`.
- A model's optional `context` list references checks with scope `context`.
  Its `caution` list references checks to flag when true. The JSON report
  retains all observations, including missing and inactive cautions.
- For a passage, add a top-level `sources` map, e.g.
  `{"paper":{"file":"paper.pdf","sha256":"<full SHA-256 hex digest>"}}`.
  A check such as `{"scope":"context","source":"paper","page":3,"text":"simulated array","label":"Methods"}`
  locates normalized text on a one-based page under `--root DIR`. UTF-8 text
  files use form feeds between pages. A changed digest stops the check. A
  missing file or phrase is unknown. Inspect negation, scope and OCR quality
  manually. Text hits cannot satisfy `require`.
- The probe fits one global offset and amplitude on the calibration row.
  It subtracts the predicted background and uses the first residual above
  `atol` (default `1e-12`) to align each row with the template. A delayed
  copy needs a zero prefix within tolerance and agreement across the entire
  overlap, covering at least half the row. The two fitted rows are excluded.
  The probe assumes a common time grid and amplitude. It does no seed search.
- Record how seeds, thresholds and calibration rows were chosen. A compatible
  explanation can coexist with others. This check cannot establish provenance,
  intent, statistical significance or a final triage verdict.
