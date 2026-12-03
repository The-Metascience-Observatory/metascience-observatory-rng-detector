"""Data-reuse scan over the PDF screen's saved sequences (rngdetect/corpus/value_store.py).

usage: python scripts/reuse_scan.py VALUES_DIR OUT_DIR [--min-n 15] [--max-papers 5] [--files LIST] [--no-rows]
                                   [--threads 6] [--memory 8GB]

Finds sequences of at least --min-n values that occur in two or more papers under the same hash key:
`key_affine` (same values at any scale, offset or axis direction), `key_affine_coarse` (re-rounded or
re-digitised copies) and `key_sorted` (the same values in another order). A key found in more than
--max-papers papers is a publisher template or a common grid and is only counted.

Most shared sequences carry no information: tick grids, constant rows, repeated patterns, straight
lines. A sequence is kept only when it is `informative`: many distinct values AND many distinct steps
between neighbours (an arithmetic or repeating pattern has few). Pairs that are one article (same PDF
md5) are dropped.

Writes OUT_DIR:
  pairs.csv        one row per pair of papers: shared sequences, longest n, keys, titles, DOIs
  groups.jsonl     every surviving key group with the rows and the first values of each copy
  many_papers.csv  informative, verified copies in more than --max-papers papers (templates, or a
                   paper mill re-using one figure): one row per key, for a glance
  pairs_same_position.csv  pairs whose copies sit at the same page coordinates (templates), set aside
  summary.json     counts at each step
Read-only on VALUES_DIR and on the mirror (titles and DOIs come from the mirrored metadata.json).
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import time
from pathlib import Path

import duckdb
import numpy as np

MIRROR = Path("/media/dan/24tb/corpora/pmc_oa")
SAMPLE_ROWS = 12     # rows kept per key found in more than --max-papers papers
VALS_MAX = 2000      # values loaded per candidate sequence for the checks (a long column's first ones)
FILE_BATCH = 2000    # value files read per batch in step 3
TEMPLATE_MAX = 200   # keys in more papers than this are not even listed as templates
KEYS = ("key_affine", "key_affine_coarse", "key_sorted")


def informative(values, min_n: int) -> bool:
    v = _arr(values)
    v = v[np.isfinite(v)]
    n = v.size
    if n < min_n:
        return False
    rng = float(v.max() - v.min())
    if not rng > 0:
        return False
    q = np.rint((v - v.min()) / rng * 1e5)
    if np.unique(q).size < max(10, 0.6 * n):
        return False
    d = np.diff(q)
    if np.unique(d).size < 0.6 * (n - 1):        # arithmetic / periodic / step patterns
        return False
    if abs(np.corrcoef(v, np.arange(n))[0, 1]) > 0.995:   # a straight line
        return False
    return True


def _arr(vals) -> np.ndarray:
    if isinstance(vals, np.ndarray):
        return vals.astype(np.float64)
    return np.asarray([x if x is not None else np.nan for x in vals], dtype=np.float64)


def agree(va, vb, keytype: str) -> bool:
    """The two copies really are one sequence up to scale and offset (in order, or sorted for
    key_sorted): after a least-squares fit of b on a, 90% of points lie within 2% of a's
    interquartile range. A hash key alone is not enough: in a column with one huge value (a year,
    an N) the rest round to the same z-scores whatever they are."""
    a, b = _arr(va), _arr(vb)
    if a.shape != b.shape:
        return False
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 8:
        return False
    tries = [(a, b)]
    if keytype == "key_sorted":
        tries = [(np.sort(a), np.sort(b)), (np.sort(a), np.sort(-b))]
    for x, y in tries:
        q1, q3 = np.percentile(x, [25, 75])
        if not q3 > q1:
            continue
        beta, alpha = np.polyfit(x, y, 1)
        if beta == 0:
            continue
        r = np.abs((y - alpha) / beta - x)
        if np.mean(r <= 0.02 * (q3 - q1)) >= 0.9:
            return True
    return False


def same_position(g) -> bool:
    """Every copy of a PDF figure sequence sits at the same page coordinates (within 0.5 pt): a
    publisher template (reporting-summary checkboxes, logos) rather than a figure re-used in another
    paper, which would almost always be laid out elsewhere. Table columns are never this."""
    if any(d["kind"] != "pdf_vector" for d in g):
        return False
    first = {}
    for d in g:
        first.setdefault(d["pmcid"], _arr(d["vals"]))
    vs = list(first.values())
    return all(v.shape == vs[0].shape and np.nanmax(np.abs(v - vs[0])) <= 0.5 for v in vs[1:])


def meta(pmcid_v: str) -> dict:
    pid = pmcid_v.split(".")[0]
    p = MIRROR / pid[:5] / pid[:7] / pmcid_v / f"{pmcid_v}.metadata.json"
    try:
        m = json.loads(p.read_text())
    except Exception:
        return {}
    def first(*ks):
        for k in ks:
            x = m.get(k)
            if x:
                return x if isinstance(x, str) else json.dumps(x)[:200]
        return ""
    return {"title": first("title", "article_title", "articleTitle"), "doi": first("doi", "DOI"),
            "journal": first("journal", "journal_title", "journalTitle"),
            "year": first("year", "publication_year", "pub_year", "date")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("values_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--min-n", type=int, default=15)
    ap.add_argument("--max-papers", type=int, default=5)
    ap.add_argument("--files", type=Path, help="text file of parquet file names (a sample)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--memory", default="8GB")
    ap.add_argument("--no-rows", action="store_true",
                    help="skip spreadsheet row sequences (a row mixes variables; copies show in columns)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    tmp = a.out_dir / "duckdb_tmp"
    tmp.mkdir(exist_ok=True)
    if a.files:
        src = [str(a.values_dir / l.strip()) for l in a.files.read_text().split() if l.strip()]
    else:
        src = str(a.values_dir / "*.parquet")
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{a.memory}'; SET threads={a.threads}; SET temp_directory='{tmp}';"
                "SET preserve_insertion_order=false")
    summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "min_n": a.min_n, "max_papers": a.max_papers}
    t0 = time.time()

    cand = a.out_dir / "candidates.parquet"
    if cand.exists():                   # resume: steps 1-2 are the slow read
        con.execute(f"CREATE TABLE c AS SELECT * FROM read_parquet('{cand}')")
        summary.update(json.loads((a.out_dir / "summary_keys.json").read_text()))
        print(f"resumed {cand}", flush=True)
    else:
        # 1. keys only: every sequence of at least min_n values
        con.execute(f"""CREATE TABLE k AS SELECT filename AS f, file_row_number AS r, pmcid, pdf_md5, n,
                        key_affine, key_affine_coarse, key_sorted
                        FROM read_parquet(?, filename=true, file_row_number=true) WHERE n >= {a.min_n}
                        {"AND axis <> 'row'" if a.no_rows else ""}""", [src])
        summary["sequences"] = con.execute("SELECT count(*) FROM k").fetchone()[0]
        summary["papers"] = con.execute("SELECT count(DISTINCT pmcid) FROM k").fetchone()[0]
        summary["read_seconds"] = round(time.time() - t0, 1)
        print(f"read {summary['sequences']} sequences from {summary['papers']} papers in "
              f"{summary['read_seconds']} s", flush=True)

        # 2. keys shared across papers; a key in many papers keeps only SAMPLE_ROWS rows (enough to list it)
        parts = []
        for key in KEYS:
            con.execute(f"""CREATE TABLE g_{key} AS SELECT {key} AS key, count(DISTINCT pmcid) AS p
                            FROM k WHERE {key} IS NOT NULL GROUP BY 1 HAVING p > 1""")
            summary[f"{key}_shared"] = con.execute(f"SELECT count(*) FROM g_{key}").fetchone()[0]
            summary[f"{key}_template"] = con.execute(
                f"SELECT count(*) FROM g_{key} WHERE p > {a.max_papers}").fetchone()[0]
            parts.append(f"""SELECT * FROM (
                SELECT '{key}' AS keytype, g.key, g.p, k.f, k.r, k.pmcid, k.pdf_md5, k.n,
                       row_number() OVER (PARTITION BY g.key ORDER BY k.pmcid) AS i
                FROM k JOIN g_{key} g ON k.{key} = g.key WHERE g.p <= {TEMPLATE_MAX})
                WHERE p <= {a.max_papers} OR i <= {SAMPLE_ROWS}""")
        con.execute("CREATE TABLE c AS " + " UNION ALL ".join(parts))
        con.execute("DROP TABLE k")
        con.execute(f"COPY c TO '{cand}' (FORMAT parquet)")
        summary["candidate_rows"] = con.execute("SELECT count(*) FROM c").fetchone()[0]
        (a.out_dir / "summary_keys.json").write_text(json.dumps(summary, indent=1))
    print(f"candidate rows {summary['candidate_rows']} ({round(time.time() - t0)} s)", flush=True)

    # 3. the candidates' values and provenance, in batches of files, values as float32 arrays
    files = [r[0] for r in con.execute("SELECT DISTINCT f FROM c ORDER BY f").fetchall()]
    groups = collections.defaultdict(list)
    cols = ["keytype", "key", "p", "f", "r", "pmcid", "pdf_md5", "n", "locator", "kind", "family", "axis",
            "role_hint", "matched", "vals"]
    for b in range(0, len(files), FILE_BATCH):
        batch = files[b:b + FILE_BATCH]
        cur = con.execute(f"""SELECT c.keytype, c.key, c.p, c.f, c.r, c.pmcid, c.pdf_md5, c.n, v.locator, v.kind,
                       v.family, v.axis, v.role_hint, v.matched, v."values"
                       FROM (SELECT * FROM c WHERE f IN (SELECT unnest(?))) c
                       JOIN (SELECT filename AS f, file_row_number AS r, locator, kind, family, axis,
                                    role_hint, matched, "values"[1:{VALS_MAX}] AS "values"
                             FROM read_parquet(?, filename=true, file_row_number=true)) v
                       USING (f, r)""", [batch, batch])
        while True:
            chunk = cur.fetchmany(20000)
            if not chunk:
                break
            for row in chunk:
                d = dict(zip(cols, row))
                d["vals"] = _arr(d["vals"]).astype(np.float32)
                groups[(d["keytype"], d["key"])].append(d)
        if b // FILE_BATCH % 10 == 0:
            print(f"  values: {b + len(batch)} of {len(files)} files ({round(time.time() - t0)} s)", flush=True)

    # 4. informative, and more than one article
    kept, n_trivial, n_same, n_pos, n_disagree = [], 0, 0, 0, 0
    pos_pairs = collections.Counter()
    templates = []
    for (keytype, key), g in groups.items():
        if not informative(g[0]["vals"], a.min_n) or (
                keytype == "key_sorted" and not informative(np.sort(g[0]["vals"][np.isfinite(g[0]["vals"])]), a.min_n)):
            n_trivial += 1          # (sorted: markers on a lattice give the same sorted values in any order)
            continue
        # keep only rows that truly agree with a row of another paper
        g = [d for d in g if any(e["pmcid"] != d["pmcid"] and agree(d["vals"], e["vals"], keytype) for e in g)]
        if len({d["pmcid"] for d in g}) < 2:
            n_disagree += 1
            continue
        if len({d["pmcid"] for d in g}) > a.max_papers:
            templates.append((keytype, key, g))
            continue
        if len({d["pdf_md5"] for d in g}) < 2 or len({d["pmcid"].split(".")[0] for d in g}) < 2:
            n_same += 1
            continue
        if same_position(g):
            n_pos += 1
            for p1, p2 in itertools.combinations(sorted({d["pmcid"] for d in g}), 2):
                pos_pairs[(p1, p2)] += 1
            continue
        kept.append((keytype, key, g))
    summary.update(groups=len(groups), trivial=n_trivial, same_article=n_same, same_position=n_pos, hash_only=n_disagree,
                   many_papers=len(templates), kept_groups=len(kept))

    # 5. per pair of papers
    pairs = collections.defaultdict(lambda: {"seqs": set(), "max_n": 0, "keys": set(), "where": []})
    for keytype, key, g in kept:
        by_paper = collections.defaultdict(list)
        for d in g:
            by_paper[d["pmcid"]].append(d)
        for p1, p2 in itertools.combinations(sorted(by_paper), 2):
            if {d["pdf_md5"] for d in by_paper[p1]} & {d["pdf_md5"] for d in by_paper[p2]}:
                continue
            e = pairs[(p1, p2)]
            e["seqs"].add((keytype, key))
            e["max_n"] = max(e["max_n"], max(d["n"] for d in g))
            e["keys"].add(keytype)
            if len(e["where"]) < 6:
                e["where"].append(f"{by_paper[p1][0]['locator']} {by_paper[p1][0]['axis']} ~ "
                                  f"{by_paper[p2][0]['locator']} {by_paper[p2][0]['axis']} (n {g[0]['n']})")
    summary["pairs"] = len(pairs)
    ids = sorted({p for pr in pairs for p in pr})
    md = {p: meta(p) for p in ids}

    with open(a.out_dir / "pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["paper_a", "paper_b", "shared_sequences", "max_n", "keys", "title_a", "title_b", "doi_a",
                    "doi_b", "journal_a", "journal_b", "year_a", "year_b", "where"])
        for (p1, p2), e in sorted(pairs.items(), key=lambda kv: (-len(kv[1]["seqs"]), -kv[1]["max_n"])):
            m1, m2 = md.get(p1, {}), md.get(p2, {})
            w.writerow([p1, p2, len(e["seqs"]), e["max_n"], "+".join(sorted(e["keys"])),
                        m1.get("title", ""), m2.get("title", ""), m1.get("doi", ""), m2.get("doi", ""),
                        m1.get("journal", ""), m2.get("journal", ""), m1.get("year", ""), m2.get("year", ""),
                        " | ".join(e["where"])])
    with open(a.out_dir / "groups.jsonl", "w") as fh:
        for keytype, key, g in sorted(kept, key=lambda t: -t[2][0]["n"]):
            fh.write(json.dumps({"keytype": keytype, "key": key, "papers": g[0]["p"], "rows": [
                {k: d[k] for k in ("pmcid", "pdf_md5", "n", "locator", "kind", "family", "axis", "role_hint",
                                   "matched", "f", "r")} | {"head": [round(float(x), 4) for x in d["vals"][:20]
                                                                       if np.isfinite(x)]}
                for d in g]}) + "\n")
    with open(a.out_dir / "pairs_same_position.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["paper_a", "paper_b", "shared_sequences"])
        for (p1, p2), c in pos_pairs.most_common():
            w.writerow([p1, p2, c])
    with open(a.out_dir / "many_papers.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["keytype", "papers", "n", "same_position", "example_pmcids", "example_titles", "where"])
        for keytype, key, g in sorted(templates, key=lambda t: -len({d["pmcid"] for d in t[2]})):
            ps = sorted({d["pmcid"] for d in g})
            w.writerow([keytype, len(ps), g[0]["n"], same_position(g), " ".join(ps[:8]),
                        " | ".join(meta(p).get("title", "")[:60] for p in ps[:3]),
                        " | ".join(sorted({f"{d['locator']} {d['axis']}" for d in g})[:5])])
    summary["seconds"] = round(time.time() - t0, 1)
    (a.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    for p in tmp.glob("*"):
        p.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    main()
