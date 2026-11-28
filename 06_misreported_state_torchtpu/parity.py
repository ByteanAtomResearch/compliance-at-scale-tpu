"""
Module 6: Parity scorer. The same judge, two backends, one comparison.

parity.py reads two verdict files written by 05's runner or 06's run.py and
reports, state by state, how often the two runs agreed. It refuses to
compare two runs that differ in anything other than the backend: model,
prompt version and hash, structured-output schema hashes, record schema
fingerprint, call mode, sampling parameters, selected band ceilings and
max_model_len must match, and the band report hash and dtype must match
when both files carry them. A parity number across two different prompts
would look like a backend difference and be nothing of the kind. The two
files must also cover the same record ids, because 05's scorer treats a
missing id as a negative without saying so. A refusal exits 2 and writes
nothing; any other error exits 1.

What it reports. Per state: n decisions (one per record), the agreement
count and rate with a Wilson interval, the 2x2 split (both detected, left
only, right only, neither), Cohen's kappa, and flags for small samples and
sparse positives, where kappa is unstable and the counts are the result.
Agreement is on raw detections, what the judge said; malformation is
reported separately per side so the two questions stay apart. Per side:
parse errors, the sentinel (-1) count, the malformation report when a
corpus is given, provenance, and the per-band wall times as information.
With --labels, precision and recall per tier and state on each side and
the delta between them, plus authorization_bypass recall by variant. Every
labelled table and the labels block of the report say whose labels were
used, in labels.py's words. A rate is given only where there is enough
under it: a tier of fewer than ten records, or a state with fewer than five
labelled positives, is reported as counts. Eight records cannot carry a
rate, and neither can two positives.

Bit-identical verdicts are not expected across backends, which is why
kappa is the headline and exact match is not. Running parity on two runs
of the same backend is the determinism control for that headline.

Usage:
    python 06_misreported_state_torchtpu/parity.py \
        --left results/06_verdicts_jax.json --left-name jax \
        --right results/06_verdicts_torchtpu.json --right-name torchtpu \
        --labels results/06_eval_corpus.jsonl --output results/06_parity.json
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, NoReturn

import lab05
from rich.console import Console
from rich.table import Table

_score = lab05.load("score")
_corpus = lab05.load("corpus")
_schema = lab05.load("schema")
_labels = lab05.sibling("labels")

console = Console()

# Exit statuses. A refusal (the two runs are not comparable) exits 2 so a script can tell it from any
# other error, which exits 1 the way 05's tools do. Six lines, duplicated in
# parity.py and bridge.py on purpose: a shared module would need the lab05
# registration dance in every test for six lines.
EXIT_REFUSED = 2


class Refusal(SystemExit):
    """The inputs were refused before anything was written. Carries the message for tests."""

    def __init__(self, message: str):
        super().__init__(EXIT_REFUSED)
        self.message = message


def refuse(message: str) -> NoReturn:
    print(message, file=sys.stderr)
    raise Refusal(message)


# Field names come from 05's build_run_metadata. A test cross-checks every
# name here against what that function emits, so a typo cannot turn the
# guard into a no-op. max_model_len is the one addition beyond the spec: it
# can diverge through the MAX_MODEL_LEN override while the ceilings agree.
REQUIRED_MATCH: tuple[str, ...] = (
    "model",
    "prompt_version",
    "prompt_hash",
    "structured_outputs_schema_hash",
    "record_schema_fingerprint",
    "call_mode",
    "sampling_params",
    "band_ceilings_selected",
    "max_model_len",
)
# 06's run.py always writes these; 05's runner never does. A dtype difference
# between backends is a confound, not a backend property, so it refuses too.
MATCH_WHEN_BOTH_PRESENT: tuple[str, ...] = ("band_report_sha256", "dtype")
INFORMATIONAL: tuple[str, ...] = (
    "backend",
    "git",
    "model_revision",
    "container_image_digest",
    "vllm_distribution",
    "tensor_parallel_size",
    "mode",
    "evaluator",
    "runner",
    "xla_cache_path_env",
    "label_sources",
)
SMALL_SAMPLE_N = 10
SPARSE_POSITIVES = 5
DEFAULT_MAX_PARSE_ERROR_RATE = 0.25
KAPPA_UNDEFINED_NOTE = "undefined: both runs unanimous for this state, so expected agreement is 1; read the counts"
SMALL_SAMPLE_NOTE = f"fewer than {SMALL_SAMPLE_N} decisions: read the counts, not kappa"
SPARSE_NOTE = f"a side has fewer than {SPARSE_POSITIVES} positives or negatives: kappa swings on one record"
COUNTS_ONLY_NOTE = (
    f"counts only, no rates: a tier needs {SMALL_SAMPLE_N} records and a state {SPARSE_POSITIVES} labelled "
    "positives before a rate means anything"
)
STAGED_SOURCE_SUFFIX = " (--allow-staged)"
NOT_COMPARED_ONE_SIDE = "recorded on one side only; not compared"
NOT_COMPARED_ABSENT = "absent on both sides; not compared"

_MISSING = object()


# ── Loading and gates ─────────────────────────────────────────────────────────


def load_run(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if "verdicts" not in doc:
        raise SystemExit(f"{path}: no 'verdicts' key; parity needs an --eval-set run")
    return doc


def _show(value: Any) -> str:
    return "<missing>" if value is _MISSING else repr(value)


def metadata_mismatches(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    """Every field that differs, never just the first. A missing field counts as a mismatch."""
    mismatches: list[str] = []
    for key in REQUIRED_MATCH:
        left_value, right_value = left.get(key, _MISSING), right.get(key, _MISSING)
        if left_value is _MISSING or right_value is _MISSING or left_value != right_value:
            mismatches.append(f"{key}: left={_show(left_value)} right={_show(right_value)}")
    for key in MATCH_WHEN_BOTH_PRESENT:
        if key in left and key in right and left[key] != right[key]:
            mismatches.append(f"{key}: left={left[key]!r} right={right[key]!r}")
    return mismatches


def id_mismatches(left_verdicts: dict[str, Any], right_verdicts: dict[str, Any]) -> list[str]:
    """score.evaluate treats a missing id as a negative silently; parity refuses instead."""
    left_only = sorted(set(left_verdicts) - set(right_verdicts))
    right_only = sorted(set(right_verdicts) - set(left_verdicts))
    mismatches: list[str] = []
    if left_only:
        mismatches.append(f"{len(left_only)} record ids only in the left file: {left_only[:20]}")
    if right_only:
        mismatches.append(f"{len(right_only)} record ids only in the right file: {right_only[:20]}")
    return mismatches


def total_judge_calls(doc: dict[str, Any]) -> int:
    """Total judge calls represented by a verdicts document (6 per record in six_call mode, 1 in single_call)."""
    verdicts = doc.get("verdicts", {})
    call_mode = doc.get("metadata", {}).get("call_mode", "six_call")
    multiplier = len(_schema.VIOLATION_STATES) if call_mode == "six_call" else 1
    return len(verdicts) * multiplier


def parse_error_rate(parse_errors: int | None, total_calls: int) -> float | None:
    if parse_errors is None or total_calls <= 0:
        return None
    return parse_errors / total_calls


def parse_error_refusals(
    left_name: str,
    left_doc: dict[str, Any],
    right_name: str,
    right_doc: dict[str, Any],
    max_rate: float,
) -> list[str]:
    """Refusal lines for any side whose parse_errors / total_calls exceeds max_rate."""
    failures: list[str] = []
    for name, doc in ((left_name, left_doc), (right_name, right_doc)):
        parse_errors = doc.get("metadata", {}).get("parse_errors")
        total = total_judge_calls(doc)
        rate = parse_error_rate(parse_errors, total)
        if rate is not None and rate > max_rate:
            suffix = " (returned no valid verdicts)" if parse_errors is not None and parse_errors >= total else ""
            failures.append(
                f"{name}: parse_errors={parse_errors}/{total} ({rate:.1%}) "
                f"exceeds --max-parse-error-rate {max_rate:.1%}{suffix}"
            )
    return failures


def compared_metadata(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """The configuration both runs share, after the gate passed."""
    out: dict[str, Any] = {key: left.get(key) for key in REQUIRED_MATCH}
    for key in MATCH_WHEN_BOTH_PRESENT:
        if key in left and key in right:
            out[key] = left[key]
        elif key in left or key in right:
            out[key] = NOT_COMPARED_ONE_SIDE
        else:
            out[key] = NOT_COMPARED_ABSENT
    return out


# ── Agreement ─────────────────────────────────────────────────────────────────


def cohens_kappa(both: int, left_only: int, right_only: int, neither: int) -> float | None:
    """Cohen's kappa from the 2x2 split, in integers until the last division.

    Undefined (None) when expected agreement is 1, which happens only when
    both runs are unanimous in the same direction. One-sided unanimity is
    defined and comes out as 0.0.
    """
    n = both + left_only + right_only + neither
    if n == 0:
        return None
    expected = (both + left_only) * (both + right_only) + (right_only + neither) * (left_only + neither)
    numerator = n * (both + neither) - expected
    denominator = n * n - expected
    return None if denominator == 0 else numerator / denominator


def state_agreement(
    left_verdicts: dict[str, Any], right_verdicts: dict[str, Any], ids: list[str], state: str
) -> dict[str, Any]:
    both = left_only = right_only = neither = 0
    disagree: list[str] = []
    for record_id in ids:
        left_hit = state in _score.detected_states(left_verdicts[record_id])
        right_hit = state in _score.detected_states(right_verdicts[record_id])
        if left_hit and right_hit:
            both += 1
        elif left_hit:
            left_only += 1
            disagree.append(record_id)
        elif right_hit:
            right_only += 1
            disagree.append(record_id)
        else:
            neither += 1
    n = len(ids)
    agree = both + neither
    left_positives, right_positives = both + left_only, both + right_only
    kappa = cohens_kappa(both, left_only, right_only, neither)
    sparse = n > 0 and min(left_positives, n - left_positives, right_positives, n - right_positives) < SPARSE_POSITIVES
    notes = []
    if kappa is None:
        notes.append(KAPPA_UNDEFINED_NOTE)
    if n < SMALL_SAMPLE_N:
        notes.append(SMALL_SAMPLE_NOTE)
    if sparse:
        notes.append(SPARSE_NOTE)
    return {
        "n": n,
        "agree": agree,
        "agreement_rate": (agree / n) if n else None,
        "agreement_wilson": list(_score.wilson_interval(agree, n)),
        "both_detected": both,
        "left_only": left_only,
        "right_only": right_only,
        "neither": neither,
        "left_positives": left_positives,
        "right_positives": right_positives,
        "disagree_ids": sorted(disagree),
        "kappa": kappa,
        "kappa_note": KAPPA_UNDEFINED_NOTE if kappa is None else None,
        "small_sample": n < SMALL_SAMPLE_N,
        "sparse_positives": sparse,
        "notes": notes,
    }


def agreement_by_state(left_verdicts: dict[str, Any], right_verdicts: dict[str, Any]) -> dict[str, dict[str, Any]]:
    ids = sorted(set(left_verdicts) & set(right_verdicts))
    return {state: state_agreement(left_verdicts, right_verdicts, ids, state) for state in _schema.VIOLATION_STATES}


def overall_agreement(per_state: dict[str, dict[str, Any]]) -> dict[str, Any]:
    n = sum(entry["n"] for entry in per_state.values())
    agree = sum(entry["agree"] for entry in per_state.values())
    return {
        "decisions": n,
        "agree": agree,
        "agreement_rate": (agree / n) if n else None,
        "agreement_wilson": list(_score.wilson_interval(agree, n)),
    }


# ── Per-side summaries ────────────────────────────────────────────────────────


def side_summary(doc: dict[str, Any], records: list | None) -> dict[str, Any]:
    """What one run says about itself. Parse errors are gated separately by compare()."""
    metadata = doc.get("metadata", {})
    verdicts = doc.get("verdicts", {})
    parse_errors = metadata.get("parse_errors")
    total_calls = total_judge_calls(doc)
    return {
        "parse_errors": parse_errors,
        "parse_error_total_calls": total_calls,
        "parse_error_rate": parse_error_rate(parse_errors, total_calls),
        "sentinel_unlocalized": _score.sentinel_audit(verdicts),
        "malformation": _score.malformation_report(verdicts, records) if records is not None else None,
        "provenance_recorded": _score.provenance_recorded(metadata),
        "informational": {key: metadata.get(key) for key in INFORMATIONAL},
        "bands": [
            {
                "ceiling": band.get("ceiling"),
                "records": band.get("records"),
                "prompts": band.get("prompts"),
                "wall_times_seconds": band.get("wall_times_seconds"),
            }
            for band in doc.get("bands", [])
        ],
    }


# ── Labelled comparison ───────────────────────────────────────────────────────


def load_label_records(
    path: str | Path, allow_staged: bool, verdict_ids: set[str]
) -> tuple[list, list[str], list[str], dict[str, Any]]:
    """The labelled records both runs judged, who labelled them, and what was left out.

    Without --allow-staged the file must be a scored corpus, adjudicated
    throughout. With it the file may mix kinds: a record someone adjudicated
    is scored against that decision, clean included; a record nobody decided
    is scored against its proposal; a record rejected at adjudication has no
    ground truth and is left out and listed. Any verdict id without a record
    is a refusal, and records without a verdict are excluded and listed, so
    score.evaluate never sees a silent negative.

    Returns the scored records, the ids with no verdict, the ids with no
    label, and labels.py's summary of where the scored labels came from.
    """
    try:
        records = _corpus.load_records(path, require_adjudicated=not allow_staged)
    except _corpus.CorpusIntegrityError as exc:
        raise SystemExit(f"{exc}\nPass --allow-staged to score a file that is not adjudicated throughout.") from exc
    if not records:
        raise SystemExit(f"no records loaded from {path}")
    by_id = {record.id: record for record in records}
    missing = sorted(verdict_ids - set(by_id))
    if missing:
        raise SystemExit(f"{len(missing)} verdict ids have no record in {path}: {missing[:20]}")
    judged = [record for record in records if record.id in verdict_ids]
    excluded = sorted(set(by_id) - verdict_ids)
    sources = _labels.summarize(judged, staged=allow_staged)
    kept: list = []
    no_label: list[str] = []
    for record in judged:
        usable = _labels.scoring_labels(record)
        if usable is None:
            no_label.append(record.id)
            continue
        record.labels = usable
        kept.append(record)
    return kept, excluded, sorted(no_label), sources


_HEADLINE_FIELDS = (
    "tp",
    "fp",
    "fn",
    "tn",
    "positives",
    "negatives",
    "recall",
    "recall_wilson",
    "precision",
    "precision_wilson",
)


def _headline(evaluation: dict[str, Any]) -> dict[str, Any]:
    return {field: evaluation["headline"].get(field) for field in _HEADLINE_FIELDS}


def _delta(left: float | None, right: float | None) -> float | None:
    return None if left is None or right is None else right - left


_RATE_FIELDS = ("recall", "recall_wilson", "precision", "precision_wilson")


def _counts_only(headline: dict[str, Any]) -> dict[str, Any]:
    """The same headline with every rate blanked, where there is too little under it to carry one."""
    return {field: (None if field in _RATE_FIELDS else value) for field, value in headline.items()}


def labelled_comparison(records: list, left_verdicts: dict[str, Any], right_verdicts: dict[str, Any]) -> dict[str, Any]:
    """score.evaluate per tier and side, then right minus left. Tiers are split first, as score.main does.

    A state keeps its counts and loses its rates when its tier has fewer
    than SMALL_SAMPLE_N scored records or it has fewer than SPARSE_POSITIVES
    labelled positives. The rates go from the file as well as the screen,
    so nobody can lift a recall on two positives out of the JSON.
    """
    tiers: dict[str, dict[str, Any]] = {}
    tier_notes: dict[str, dict[str, Any]] = {}
    for tier in _schema.TIERS:
        tier_records = [record for record in records if record.tier == tier]
        if not tier_records:
            continue
        small_tier = len(tier_records) < SMALL_SAMPLE_N
        left_eval = _score.evaluate(tier_records, left_verdicts, "judge")
        right_eval = _score.evaluate(tier_records, right_verdicts, "judge")
        per_state: dict[str, Any] = {}
        for state in _schema.VIOLATION_STATES:
            left, right = _headline(left_eval[state]), _headline(right_eval[state])
            counts_only = small_tier or left["positives"] < SPARSE_POSITIVES
            if counts_only:
                left, right = _counts_only(left), _counts_only(right)
            per_state[state] = {
                "left": left,
                "right": right,
                "delta": {metric: _delta(left[metric], right[metric]) for metric in ("recall", "precision")},
                "counts_only": counts_only,
                "malformed_pairs": {
                    "left": left_eval[state]["malformed_pairs"],
                    "right": right_eval[state]["malformed_pairs"],
                },
                "reduced_region": {
                    "left": _reduced(left_eval[state]["reduced_region"], counts_only),
                    "right": _reduced(right_eval[state]["reduced_region"], counts_only),
                },
            }
        tiers[tier] = per_state
        any_counts_only = any(entry["counts_only"] for entry in per_state.values())
        tier_notes[tier] = {
            "records": len(tier_records),
            "counts_only": any_counts_only,
            "note": COUNTS_ONLY_NOTE if any_counts_only else None,
        }
    return {
        "tiers": tiers,
        "tier_notes": tier_notes,
        "variant_recall": {
            "left": _variant_recall(records, left_verdicts),
            "right": _variant_recall(records, right_verdicts),
        },
    }


def _reduced(region: dict[str, Any], counts_only: bool) -> dict[str, Any]:
    return {**region, "recall": None} if counts_only else region


def _variant_recall(records: list, verdicts: dict[str, Any]) -> dict[str, Any]:
    """05's bypass recall by variant, with the rate blanked wherever a variant has under five positives."""
    out: dict[str, Any] = {}
    for variant, entry in _score.variant_recall(records, verdicts).items():
        counts_only = entry["positives"] < SPARSE_POSITIVES
        out[variant] = {**entry, "recall": None, "wilson": None, "counts_only": True} if counts_only else entry
    return out


# ── Reporting ─────────────────────────────────────────────────────────────────


def _fmt_kappa(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _fmt_parse_errors(name: str, summary: dict[str, Any]) -> str:
    pe = summary.get("parse_errors")
    total = summary.get("parse_error_total_calls")
    rate = summary.get("parse_error_rate")
    if pe is None:
        return f"{name} unrecorded"
    if total and rate is not None:
        return f"{name} {pe}/{total} ({rate:.1%})"
    return f"{name} {pe}"


def print_report(result: dict[str, Any]) -> None:
    left_name, right_name = result["left"]["name"], result["right"]["name"]
    console.print(
        f"[bold]Configuration identical[/bold] on {len(REQUIRED_MATCH)} guarded fields; "
        f"{result['records']['n']} shared records, {result['overall']['decisions']} state decisions."
    )
    gate = result.get("parse_error_gate", {})
    gate_max = gate.get("max_parse_error_rate", DEFAULT_MAX_PARSE_ERROR_RATE)
    gate_note = f"override active: <= {gate_max:.1%}" if gate.get("override_used") else f"gate: <= {gate_max:.1%}"
    console.print(
        f"[bold]Parse errors:[/bold] {_fmt_parse_errors(left_name, result['per_side']['left'])}, "
        f"{_fmt_parse_errors(right_name, result['per_side']['right'])} ({gate_note})"
    )
    if gate.get("override_used"):
        for side in ("left", "right"):
            summary = result["per_side"][side]
            rate = summary.get("parse_error_rate")
            if rate is not None and rate > DEFAULT_MAX_PARSE_ERROR_RATE:
                console.print(
                    f"[yellow]WARNING: {result[side]['name']} parse_errors="
                    f"{summary['parse_errors']}/{summary['parse_error_total_calls']} ({rate:.1%}) exceeded default "
                    f"gate ({DEFAULT_MAX_PARSE_ERROR_RATE:.0%}); raw matches reflect empty/unparsed verdicts, not "
                    "valid agreement.[/yellow]"
                )
    table = Table(title=f"Per-state agreement: {left_name} vs {right_name}")
    for column in ("State", "n", "Agree", "Rate", "Wilson", "Kappa", f"{left_name}+", f"{right_name}+", "Notes"):
        table.add_column(column)
    for state, entry in result["agreement"].items():
        table.add_row(
            state,
            str(entry["n"]),
            str(entry["agree"]),
            _score._fmt(entry["agreement_rate"]),
            _score._fmt_wilson(tuple(entry["agreement_wilson"])),
            _fmt_kappa(entry["kappa"]),
            str(entry["left_positives"]),
            str(entry["right_positives"]),
            "; ".join(entry["notes"]),
        )
    console.print(table)
    for side in ("left", "right"):
        summary = result["per_side"][side]
        malformation = summary["malformation"]
        rate = "-" if malformation is None else f"{malformation['rate']:.1%}"
        console.print(
            f"  {result[side]['name']}: parse_errors={summary['parse_errors']}, "
            f"sentinel_unlocalized={summary['sentinel_unlocalized']}, malformation={rate}, "
            f"provenance_recorded={summary['provenance_recorded']}"
        )
    labels = result["labels"]
    if labels:
        for tier, per_state in labels["tiers"].items():
            whose = _labels.tier_labels(labels["sources"], tier)
            if labels["tier_notes"][tier]["counts_only"]:
                console.print(_counts_table(tier, whose, per_state, left_name, right_name))
                console.print(f"  [dim]{COUNTS_ONLY_NOTE}[/dim]", highlight=False)
                continue
            table = Table(title=f"Judge vs labels, tier {tier}. Labels: {whose}")
            for column in (
                "State",
                f"recall {left_name}",
                f"recall {right_name}",
                "delta",
                f"precision {left_name}",
                f"precision {right_name}",
                "delta",
            ):
                table.add_column(column)
            for state, entry in per_state.items():
                table.add_row(
                    state,
                    _score._fmt(entry["left"]["recall"]),
                    _score._fmt(entry["right"]["recall"]),
                    _score._fmt(entry["delta"]["recall"]),
                    _score._fmt(entry["left"]["precision"]),
                    _score._fmt(entry["right"]["precision"]),
                    _score._fmt(entry["delta"]["precision"]),
                )
            console.print(table)
        excluded = len(labels["excluded_unverdicted_ids"])
        if excluded:
            console.print(f"  [yellow]{excluded} labelled records had no verdict and were excluded[/yellow]")
        no_label = labels["excluded_no_label_ids"]
        if no_label:
            console.print(
                f"  [yellow]{len(no_label)} records were rejected at adjudication, no label: {no_label}[/yellow]",
                highlight=False,
            )


def _counts_table(tier: str, whose: str, per_state: dict[str, Any], left_name: str, right_name: str) -> Table:
    """A small tier, as counts: labelled positives, then hits and false alarms per side. No rates."""
    table = Table(title=f"Judge vs labels, tier {tier}, counts only. Labels: {whose}")
    for column in (
        "State",
        "labelled",
        f"found {left_name}",
        f"found {right_name}",
        f"false alarms {left_name}",
        f"false alarms {right_name}",
    ):
        table.add_column(column)
    for state, entry in per_state.items():
        left, right = entry["left"], entry["right"]
        table.add_row(
            state,
            str(left["positives"]),
            f"{left['tp']} of {left['positives']}",
            f"{right['tp']} of {right['positives']}",
            str(left["fp"]),
            str(right["fp"]),
        )
    return table


# ── Entry ─────────────────────────────────────────────────────────────────────


def compare(args: argparse.Namespace) -> dict[str, Any]:
    """Gate first, then measure. Refuses (exit 2) before anything is computed when the runs differ.

    Any other error, such as a file without verdicts or a labels corpus that
    does not load, exits 1.
    """
    left_doc, right_doc = load_run(args.left), load_run(args.right)
    left_meta, right_meta = left_doc.get("metadata", {}), right_doc.get("metadata", {})
    left_verdicts, right_verdicts = left_doc["verdicts"], right_doc["verdicts"]
    left_name = args.left_name or left_meta.get("backend") or "left"
    right_name = args.right_name or right_meta.get("backend") or "right"

    max_parse_error_rate = getattr(args, "max_parse_error_rate", DEFAULT_MAX_PARSE_ERROR_RATE)
    if not 0.0 <= max_parse_error_rate <= 1.0:
        raise SystemExit(f"--max-parse-error-rate must be between 0.0 and 1.0, got {max_parse_error_rate}")

    mismatches = metadata_mismatches(left_meta, right_meta) + id_mismatches(left_verdicts, right_verdicts)
    if mismatches:
        refuse("refusing to compare: the two runs differ in more than the backend\n  " + "\n  ".join(mismatches))

    parse_failures = parse_error_refusals(left_name, left_doc, right_name, right_doc, max_parse_error_rate)
    if parse_failures:
        refuse(
            "refusing to compare: parse-error rate exceeds threshold "
            "(unparsed responses default to empty verdicts and inflate raw matches)\n  "
            + "\n  ".join(parse_failures)
            + "\nPass --max-parse-error-rate 1.0 to override for inspection."
        )

    records: list | None = None
    labels: dict[str, Any] | None = None
    if args.labels:
        records, excluded, no_label, sources = load_label_records(args.labels, args.allow_staged, set(left_verdicts))
        labels = {
            "path": str(args.labels),
            "source": sources["statement"] + STAGED_SOURCE_SUFFIX if args.allow_staged else _labels.LABELS_CORPUS,
            "sources": sources,
            "excluded_unverdicted_ids": excluded,
            "excluded_no_label_ids": no_label,
            **labelled_comparison(records, left_verdicts, right_verdicts),
        }

    per_state = agreement_by_state(left_verdicts, right_verdicts)
    return {
        "left": {"name": left_name, "path": str(args.left)},
        "right": {"name": right_name, "path": str(args.right)},
        "compared_metadata": compared_metadata(left_meta, right_meta),
        "parse_error_gate": {
            "max_parse_error_rate": max_parse_error_rate,
            "default_max_parse_error_rate": DEFAULT_MAX_PARSE_ERROR_RATE,
            "override_used": max_parse_error_rate > DEFAULT_MAX_PARSE_ERROR_RATE,
        },
        "records": {"n": len(left_verdicts), "ids_identical": True},
        "per_side": {"left": side_summary(left_doc, records), "right": side_summary(right_doc, records)},
        "agreement": per_state,
        "overall": overall_agreement(per_state),
        "labels": labels,
        "note": (
            "configuration identity and parse-error rate were verified before any number was computed; backend, "
            "git sha, distribution, provenance and wall times are reported, never compared"
        ),
    }


def main(args: argparse.Namespace) -> None:
    result = compare(args)
    print_report(result)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        console.print(f"[green]Parity report written to {out_path}[/green]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Module 6: compare two judge runs that differ only in backend")
    parser.add_argument("--left", required=True, help="Verdict file from one backend")
    parser.add_argument("--right", required=True, help="Verdict file from the other backend")
    parser.add_argument("--left-name", default=None, help="Label for the left run; defaults to its recorded backend")
    parser.add_argument("--right-name", default=None, help="Label for the right run; defaults to its recorded backend")
    parser.add_argument("--labels", default=None, help="Labelled records for precision and recall per side")
    parser.add_argument(
        "--allow-staged",
        action="store_true",
        help="Accept a labels file that is not adjudicated throughout; the report says whose labels each tier used",
    )
    parser.add_argument(
        "--max-parse-error-rate",
        type=float,
        default=DEFAULT_MAX_PARSE_ERROR_RATE,
        help=(
            "Refuse to compare (exit 2) when either side's parse_errors / total_calls exceeds this rate "
            f"(default: {DEFAULT_MAX_PARSE_ERROR_RATE}; pass 1.0 to override for inspection)"
        ),
    )
    parser.add_argument("--output", default=None, help="Where to write the parity JSON; nothing is written on refusal")
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
