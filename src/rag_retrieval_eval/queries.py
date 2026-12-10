"""Labeled synthetic queries with graded relevance for retrieval metrics.

relevant: mapping of chunk_id -> graded relevance (1..3). Graded labels feed nDCG;
binary presence feeds recall@k and MRR (any grade > 0 counts as relevant).

failure_case: query whose answer is not in the corpus; used to demo retrieval miss
and refused grounding.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LabeledQuery:
    query_id: str
    text: str
    # Filled after chunking by resolve_relevance(); authors list doc_id preferences.
    # For authoring we store expected_doc_ids and optional phrase anchors.
    expected_docs: tuple[str, ...]
    # Optional substrings that must appear in a relevant chunk (disambiguates multi-chunk docs).
    must_contain: tuple[str, ...] = ()
    grade: int = 3
    kind: str = "keyword"  # keyword | paraphrase | failure
    notes: str = ""
    failure_case: bool = False


# expected_docs point at document ids; chunk ids are resolved after chunking.
QUERIES: tuple[LabeledQuery, ...] = (
    LabeledQuery(
        "q_tic_threshold",
        "What TIC CV% threshold marks an LC-MS instrument UNHEALTHY?",
        ("doc_calibration",),
        must_contain=("8.0",),
        kind="keyword",
        notes="Exact jargon; BM25 should rank well.",
    ),
    LabeledQuery(
        "q_intensity_window",
        "Allowed intensity drift for reference ion m/z 508.2 versus weekly baseline?",
        ("doc_calibration",),
        must_contain=("15 percent",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_paraphrase_health",
        "When does the instrument look unhealthy based on rolling signal variability?",
        ("doc_calibration", "doc_scoring"),
        must_contain=("TIC CV%", "8.0"),
        grade=3,
        kind="paraphrase",
        notes="Avoids the TIC CV% phrase in the query; dense should help.",
    ),
    LabeledQuery(
        "q_fleet_monitor",
        "How does the fleet monitor decide a unit should not take new batches?",
        ("doc_scoring", "doc_calibration"),
        must_contain=("blocked", "UNHEALTHY", "unhealthy"),
        kind="paraphrase",
    ),
    LabeledQuery(
        "q_carryover",
        "At what blank peak-area percentage is carryover flagged?",
        ("doc_blank",),
        must_contain=("0.2 percent",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_plasma_storage",
        "How cold must plasma be stored after receipt, and how quickly?",
        ("doc_custody",),
        must_contain=("minus 80", "30 minutes"),
        kind="keyword",
    ),
    LabeledQuery(
        "q_raw_retention",
        "How long are Thermo .raw files kept in cold storage?",
        ("doc_retention",),
        must_contain=("seven years",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_paraphrase_archive",
        "What is the long-term archival period for primary instrument files after the hot window?",
        ("doc_retention",),
        must_contain=("seven years",),
        kind="paraphrase",
        notes="Paraphrase of raw retention; no '.raw' in the query.",
    ),
    LabeledQuery(
        "q_incident_sla",
        "After how many minutes of LC-MS downtime during production do we open a Sev-2 incident?",
        ("doc_incident",),
        must_contain=("45 minutes",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_solvent_purge",
        "Purge steps when leaving a high-salt aqueous method for an organic-rich method?",
        ("doc_hplc_solvent",),
        must_contain=("ten minutes", "fifteen minutes"),
        kind="keyword",
    ),
    LabeledQuery(
        "q_needle_seat",
        "When must the autosampler needle seat be replaced?",
        ("doc_autosampler",),
        must_contain=("2,000", "90 days"),
        kind="keyword",
    ),
    LabeledQuery(
        "q_manual_integration",
        "When is manual peak reintegration allowed, and what must the audit trail show?",
        ("doc_integration",),
        must_contain=("reason code", "shoulder"),
        kind="keyword",
    ),
    LabeledQuery(
        "q_freezer_hold",
        "When do plasma biobank boxes go on QA hold after a temperature excursion?",
        ("doc_temp",),
        must_contain=("minus 60", "60 minutes"),
        kind="keyword",
    ),
    LabeledQuery(
        "q_paraphrase_cold_chain",
        "What temperature breach duration forces a quality hold on frozen biobank inventory?",
        ("doc_temp",),
        must_contain=("QA hold", "minus 60"),
        kind="paraphrase",
    ),
    LabeledQuery(
        "q_spare_needles",
        "How many ESI spray needles should be kept on hand as critical spares?",
        ("doc_spares",),
        must_contain=("two ESI",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_training_solo",
        "How many supervised batches before an operator gets solo release authority?",
        ("doc_training",),
        must_contain=("ten supervised",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_mass_ppm",
        "Acceptable Orbitrap-X mass error for the primary reference ion?",
        ("doc_mass_accuracy",),
        must_contain=("3 ppm",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_transfer_bias",
        "Mean bias limit versus the source instrument for a method transfer bridging set?",
        ("doc_transfer",),
        must_contain=("10 percent",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_queue_priority",
        "What is the highest priority class in the shared LC-MS queue?",
        ("doc_queue",),
        must_contain=("stability timepoint",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_paraphrase_evacuate",
        "What should operators do first if there is a solvent spill with an active fire alarm?",
        ("doc_shutdown",),
        must_contain=("Evacuate", "stop the current sequence", "close the ESI"),
        kind="paraphrase",
    ),
    LabeledQuery(
        "q_waste_halogen",
        "Must halogenated and non-halogenated organic waste share a can?",
        ("doc_waste",),
        must_contain=("separate labeled",),
        kind="keyword",
    ),
    LabeledQuery(
        "q_failure_wifi",
        "What is the lab guest Wi-Fi password and network name?",
        (),
        kind="failure",
        failure_case=True,
        notes="Intentionally absent from the corpus; retrieval and grounding should fail closed.",
    ),
)


def load_queries() -> list[LabeledQuery]:
    return list(QUERIES)
