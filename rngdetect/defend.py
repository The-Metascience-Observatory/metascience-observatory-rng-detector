"""Test competing explanations for an *existing* match, without modifying it.

Run python -m rngdetect.defend plan.json --root sources --facts facts.json.
Plans contain data only. An analyst chooses the target, predictions and scopes.
A located passage is only an observation of wording, never an automatic
interpretation of a paper, an inference about intent or a detector verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import operator
import re
import unicodedata
from pathlib import Path

OPS = {"==": operator.eq, "<=": operator.le, ">=": operator.ge,
       "<": operator.lt, ">": operator.gt}


def residual_probe(observed, draws, calibration, template, *, atol=1e-12):
    """Check whether fixed PRNG draws leave varying signals or a copied template.

    Both inputs are aligned 2-D arrays (channels x samples), supplied by the
    analyst. Fit one global offset and amplitude on an inactive calibration
    channel. Learn the pulse from another channel, then test all others at
    their first nonzero residual. No search over filters, shifts, or seeds.
    A match uses the complete overlapping prefix and needs at least half
    the samples. Later onsets are explicitly unclassified.
    """
    import numpy as np
    a, z = (np.asarray(x, dtype=float) for x in (observed, draws))
    if a.ndim != 2 or a.shape != z.shape or min(a.shape) < 3:
        raise ValueError("Expected aligned 2-D arrays with at least three channels and samples")
    if not np.isfinite(a).all() or not np.isfinite(z).all() or not 0 < atol < math.inf:
        raise ValueError("Expected finite values and a positive tolerance")
    if not all(isinstance(i, (int, np.integer)) and not isinstance(i, bool) and 0 <= i < len(a)
               for i in (calibration, template)) or calibration == template:
        raise ValueError("Choose two distinct valid calibration and template rows")
    if np.ptp(z[calibration]) == 0:
        raise ValueError("Constant random draws in calibration row")
    slope, offset = np.polyfit(z[calibration], a[calibration], 1)
    residual = a - (offset + slope * z)
    if not np.isfinite(residual).all() or abs(slope) * np.ptp(z[calibration]) <= 2 * atol:
        raise ValueError("Calibration needs a finite, detectable noise component")
    if abs(residual[calibration]).max() > atol:
        raise ValueError("Calibration channel does not fit the proposed noise model")
    wave = residual[template]
    support = np.flatnonzero(abs(wave) > atol)
    if not support.size:
        raise ValueError("Template channel has no detectable signal")
    flat, delayed, other = [], [], []
    for i, v in enumerate(residual):
        if i in (calibration, template):
            continue
        nz = np.flatnonzero(abs(v) > atol)
        if not nz.size:
            flat.append(i)
            continue
        lag = int(nz[0] - support[0])
        if (0 <= lag <= len(v) // 2 and abs(v[:lag]).max(initial=0) <= atol
                and abs(v[lag:] - wave[:len(v)-lag]).max() <= atol):
            delayed.append({"row": i, "lag": lag})
        else:
            other.append(i)
    return dict(offset=float(offset), slope=float(slope), flat=flat,
                delayed=delayed, unexplained=other)


def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-[ \t]*\r?\n\s*(?=\w)", "", text)
    return " ".join(text.casefold().split())


def _pages(root, spec, requested):
    path = (root / spec["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Source path outside input root")
    if not path.is_file():
        return None, {}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            pages = {i: normalize(doc[i - 1].get_text()) for i in requested if i <= len(doc)}
    else:
        pages = {i: normalize(t) for i, t in enumerate(
            path.read_text(encoding="utf-8-sig").split("\f"), 1) if i in requested}
    return digest, pages


def _compare(value, op, threshold):
    if op not in OPS:
        raise ValueError(f"Unknown operator {op}")
    for x in ((threshold,) if value is None else (threshold, value)):
        if type(x) not in (float, int, bool) or not math.isfinite(x):
            raise ValueError("Expected a finite numeric value or a boolean")
    if type(threshold) is bool and op != "==":
        raise ValueError("Invalid threshold")
    if value is None:
        return None
    if (type(value) is bool) != (type(threshold) is bool):
        raise ValueError("Cannot compare a boolean with a number")
    return OPS[op](value, threshold)


def assess(plan, facts, root="."):
    """Evaluate fixed predictions. Only target tests can support an explanation.

    'require' is conjunctive and accepts only target metrics. A failed prediction counts against the
    specific model. 'context' and 'caution' present evidence separately, and
    neither substitutes for a missing target test. A missing passage may reflect
    OCR or version differences, so it cannot establish the opposite assertion.
    """
    checks = plan["checks"]
    sources = plan.get("sources", {})
    root = Path(root).resolve()
    requested = {name: set() for name in sources}
    for check in checks.values():
        if check["scope"] not in {"target", "context"}:
            raise ValueError("Each check needs a scope")
        if ("source" in check) == ("metric" in check):
            raise ValueError("Specify one evidence source or metric per check")
        if "source" in check:
            if type(check["page"]) is not int or check["page"] < 1 or not normalize(check["text"]):
                raise ValueError("Use one-based pages and nonempty literal passages")
            requested[check["source"]].add(check["page"])
    docs = {k: _pages(root, sources[k], pages) for k, pages in requested.items()}
    evidence = {}
    for name, check in checks.items():
        row = dict(check)
        if "source" in check:
            digest, pages = docs[check["source"]]
            page = pages.get(check["page"], "")
            found = normalize(check["text"]) in page
            row.update(sha256=digest, result=True if found else None,
                       observation="located" if found else
                       ("missing source" if digest is None else "passage not located"))
        else:
            value = facts.get(check["metric"])
            row.update(value=value, result=_compare(value, check["op"], check["expect"]))
        evidence[name] = row

    models = {}
    for name, model in plan["hypotheses"].items():
        required = model["require"]
        if not isinstance(required, list) or not required or any(
                evidence[k]["scope"] != "target" or "metric" not in evidence[k] for k in required):
            raise ValueError("Require one or more target metrics, excluding context and text matches")
        for k in model.get("context", []):
            if evidence[k]["scope"] != "context":
                raise ValueError("Expected contextual evidence")
        groups = {key: [k for k in required if evidence[k]["result"] is v]
                  for key, v in (("met", True), ("failed", False), ("missing", None))}
        cautions = [k for k in model.get("caution", []) if evidence[k]["result"] is True]
        status = ("inconsistent" if groups["failed"] else
                  "unresolved" if groups["missing"] else "consistent")
        models[name] = {**model, **groups, "status": status, "active_cautions": cautions}
    return {"target": plan["target"], "hypotheses": models, "checks": evidence}


def render(result):
    lines = ["# " + result["target"], "",
             "Results apply only to the stated predictions. No automatic change to triage.", ""]
    for name, model in result["hypotheses"].items():
        lines.extend([f"## {name} ({model['status']})", ""])
        for group in ("met", "failed", "missing", "context", "active_cautions"):
            for key in model.get(group, []):
                row = result["checks"][key]
                label = "caution" if group == "active_cautions" else group
                if "metric" in row:
                    value = "unknown" if row["value"] is None else row["value"]
                    detail = f"{value} (test {row['op']} {row['expect']})"
                else:
                    detail = f"{row['source']} p. {row['page']}, {row['observation']}"
                lines.append(f"- [{label}] {row['label']} — {detail}")
        lines.extend(["", model.get("follow_up", ""), ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--facts", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    facts = json.loads(args.facts.read_bytes()) if args.facts else {}
    result = assess(plan, facts, args.root)
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else render(result))


if __name__ == "__main__":
    main()
