"""Synthetic Acme Lab Ops knowledge base.

Every document is labeled SYNTHETIC. No client data. Content is invented so
retrieval metrics can be scored against labeled queries without leaking real SOPs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    tags: tuple[str, ...] = ()

    @property
    def labeled_text(self) -> str:
        return f"[SYNTHETIC] {self.title}\n\n{self.text}"


# Corpus designed so BM25 and dense diverge on paraphrase queries while both
# succeed on exact keyword asks. One topic (guest Wi-Fi) is intentionally absent.
DOCUMENTS: tuple[Document, ...] = (
    Document(
        "doc_calibration",
        "LC-MS daily calibration and TIC CV% gate",
        (
            "Before the first analytical batch of the day, run the system suitability mix on "
            "instrument class Orbitrap-X and TripleQuad-Q. Compute the rolling total ion "
            "chromatogram coefficient of variation (TIC CV%) over the last 30 injections. "
            "If TIC CV% exceeds 8.0 percent, mark the instrument UNHEALTHY and block batch "
            "release until a successful recalibration. Intensity for the reference ion "
            "m/z 508.2 must stay within 15 percent of the weekly baseline mean. Record the "
            "gate result in the instrument log with operator initials and UTC timestamp. "
            "A failed gate requires a blank, then a fresh suitability mix, then a second "
            "rolling window. Two consecutive failures escalate to the on-call MS lead."
        ),
        ("calibration", "tic", "lcms"),
    ),
    Document(
        "doc_blank",
        "Blank injection and carryover protocol",
        (
            "Insert a solvent blank after every high-concentration standard and after any "
            "sample above the upper limit of quantification. Carryover is flagged when the "
            "analyte peak area in the blank exceeds 0.2 percent of the preceding injection. "
            "If carryover is flagged, run two additional blanks. If the third blank is still "
            "above threshold, pause the sequence and flush the autosampler needle for five "
            "minutes with the strong wash solvent. Do not resume the batch until a clean "
            "blank is observed. Document blank peak areas in the sequence report."
        ),
        ("blank", "carryover"),
    ),
    Document(
        "doc_custody",
        "Sample chain of custody",
        (
            "Every clinical research sample must carry a unique barcode from receipt through "
            "disposal. On receipt, scan the barcode, verify the shipper seal, and photograph "
            "any damaged packaging. Store plasma at minus 80 C within 30 minutes of receipt. "
            "Transfers between freezers require dual sign-off in the custody log. Aliquoting "
            "must preserve a parent residual of at least 100 microliters when volume allows. "
            "Custody records are retained for seven years after study closeout."
        ),
        ("custody", "sample"),
    ),
    Document(
        "doc_retention",
        "Raw data retention and archival",
        (
            "Thermo .raw files and processed peak tables are retained online for 90 days, "
            "then moved to cold object storage for seven years. Deletion before the retention "
            "end date requires written approval from Quality and the study sponsor contact. "
            "Checksums (SHA-256) are computed at ingest and verified on every restore. "
            "Derived CSVs used in dashboards are regenerable and are not the record of truth; "
            "the .raw file plus the processing method version are."
        ),
        ("retention", "raw"),
    ),
    Document(
        "doc_incident",
        "Instrument downtime incident response",
        (
            "When an LC-MS unit is offline more than 45 minutes during a production window, "
            "open an incident ticket with severity Sev-2. Notify the queue owner and move "
            "pending batches to a qualified backup instrument of the same class if available. "
            "Do not transfer a method across instrument classes without a bridging run. "
            "Capture last healthy TIC CV%, last successful calibration time, and any vacuum "
            "or temperature alarms. Close the incident only after a passing suitability mix "
            "and a documented root cause category (hardware, consumable, method, facility)."
        ),
        ("incident", "downtime"),
    ),
    Document(
        "doc_hplc_solvent",
        "HPLC solvent changeover",
        (
            "When switching from a high-salt aqueous mobile phase to an organic-rich method, "
            "purge each pump line with water for ten minutes, then with the new organic "
            "solvent for fifteen minutes at 1.0 mL/min. Never leave ammonium acetate buffers "
            "in the lines overnight. Column equilibration requires twenty column volumes of "
            "starting mobile phase before the first injection. Log solvent lot numbers for "
            "each changeover. If pressure rises more than 20 percent above the method baseline "
            "within the first five injections, stop and inspect the inline filter."
        ),
        ("hplc", "solvent"),
    ),
    Document(
        "doc_autosampler",
        "Autosampler preventive maintenance",
        (
            "Replace the autosampler needle seat every 2,000 injections or every 90 days, "
            "whichever comes first. Inspect the rotor seal monthly for scoring. Use only "
            "vendor-specified wash solvents; household solvents void the maintenance record. "
            "After needle replacement, run the manufacturer alignment routine and three "
            "precision checks on a mid-level standard. Coefficient of variation across those "
            "three injections must be under 2.0 percent before returning the unit to service."
        ),
        ("autosampler", "maintenance"),
    ),
    Document(
        "doc_integration",
        "Peak integration rules",
        (
            "Use the validated processing method version pinned in the study binder. Manual "
            "reintegration is allowed only when the automated baseline clearly truncates a "
            "shoulder peak, and every manual edit must include a reason code. Do not smooth "
            "away peaks below the limit of detection to force a non-detect. Audit trail entries "
            "must show operator, UTC time, old area, new area, and reason. Spot-check 5 percent "
            "of integrations each week; discrepancy rate above 3 percent triggers retraining."
        ),
        ("integration", "peaks"),
    ),
    Document(
        "doc_temp",
        "Temperature excursion SOP",
        (
            "Freezer alarms at minus 70 C or warmer require immediate response. Move samples "
            "to a qualified backup freezer within 15 minutes if the primary unit cannot be "
            "restored. Log start and end temperatures, duration, and whether the excursion "
            "crossed the product-specific limit. For plasma biobank lots, any excursion above "
            "minus 60 C for more than 60 minutes places the affected boxes on QA hold pending "
            "stability review. Do not discard samples during the hold without QA sign-off."
        ),
        ("temperature", "freezer"),
    ),
    Document(
        "doc_spares",
        "Critical spare parts and vendor contacts",
        (
            "Keep on hand: two ESI spray needles, one spare vacuum pump oil kit, one column "
            "of each validated method type, and one autosampler syringe. Preferred vendor for "
            "Orbitrap-class parts is Northbridge Analytical Supply (contract NA-441). For "
            "after-hours hardware failures, call the on-call MS engineer roster posted in the "
            "lab Slack channel #ms-ops. Do not order non-qualified third-party vacuum parts "
            "for regulated instruments without Facilities engineering approval."
        ),
        ("spares", "vendor"),
    ),
    Document(
        "doc_training",
        "Operator training requirements",
        (
            "New LC-MS operators complete a three-module curriculum: safety and waste, "
            "instrument startup and shutdown, and batch release criteria. Shadowing requires "
            "ten supervised batches before solo release authority. Annual refresher covers "
            "calibration gates, blank protocol, and incident escalation. Training records "
            "live in the LMS; paper sign-in sheets are not sufficient evidence for audit."
        ),
        ("training",),
    ),
    Document(
        "doc_audit",
        "Electronic audit trail requirements",
        (
            "All processing software used for regulated studies must retain an immutable "
            "audit trail of method edits, integration changes, and user authentication events. "
            "Shared generic accounts are prohibited. Password rotation is 90 days. Export "
            "audit trail excerpts with each study data package. Time synchronization uses "
            "NTP; clocks drifting more than 30 seconds from NTP are a finding."
        ),
        ("audit", "compliance"),
    ),
    Document(
        "doc_transfer",
        "Method transfer checklist",
        (
            "Transferring a quantitative LC-MS method to a new instrument requires: locked "
            "method file hash, bridging set of at least twelve samples spanning the calibration "
            "range, parallel precision under 5 percent RSD, and mean bias within 10 percent "
            "versus the source instrument. Failures restart the bridging set after hardware "
            "checks. Document acceptance in the method transfer form MT-17. Cross-class "
            "transfers (Orbitrap to TripleQuad) additionally require selectivity review."
        ),
        ("transfer", "method"),
    ),
    Document(
        "doc_mass_accuracy",
        "Mass accuracy verification",
        (
            "Verify mass accuracy daily with the lock-mass / calibration mix. For Orbitrap-X, "
            "acceptable mass error is within 3 ppm for the primary reference ion. If error "
            "exceeds 3 ppm, run the instrument calibration wizard, then re-check. Persistent "
            "error after calibration indicates ion-optics contamination or a failing voltage "
            "supply; open a hardware ticket. TripleQuad-Q uses unit resolution checks rather "
            "than ppm mass error; confirm Q1 and Q3 calibration ions are centered."
        ),
        ("mass", "accuracy"),
    ),
    Document(
        "doc_shutdown",
        "Emergency shutdown procedure",
        (
            "On fire alarm, solvent leak, or uncontrolled vacuum failure: stop the current "
            "sequence, close the ESI source, shut the LC pumps, and leave the vacuum system "
            "in safe standby per the manufacturer panel. Evacuate if the alarm requires it. "
            "Do not attempt column removal during an active spill. After clearance, Facilities "
            "must sign the re-entry checklist before powering LC modules. Report near-misses "
            "in the EHS portal within one business day."
        ),
        ("shutdown", "safety"),
    ),
    Document(
        "doc_scoring",
        "Fleet health scoring overview",
        (
            "The lab fleet monitor scores each LC-MS unit from rolling TIC CV% and reference "
            "ion intensity. Scores update about once per second while a sequence runs. Units "
            "below the unhealthy threshold are visually flagged on the dashboard and blocked "
            "from new batch assignment until the calibration gate passes. The scoring logic is "
            "intentionally simple and interpretable: variability and intensity, not a black-box "
            "classifier. Replay of Thermo .raw files is supported for offline review."
        ),
        ("scoring", "fleet"),
    ),
    Document(
        "doc_waste",
        "Solvent waste and hazardous disposal",
        (
            "Collect halogenated and non-halogenated organic waste in separate labeled cans. "
            "Do not pour mobile phase waste into the sink. Full cans are closed, tagged with "
            "start date and contents, and moved to the satellite accumulation area within "
            "three days of becoming full. EHS schedules pickup every Tuesday. Broken glass "
            "and contaminated pipette tips go in the sharps/biohard container, not regular trash."
        ),
        ("waste", "ehs"),
    ),
    Document(
        "doc_queue",
        "Batch queue priority rules",
        (
            "Priority order for the shared LC-MS queue: (1) stability timepoint samples with "
            "a same-day expiry, (2) clinical study samples with protocol-defined turnaround, "
            "(3) method validation runs on the booked instrument, (4) research R&D injections. "
            "Operators may not bump a lower priority batch ahead without the queue owner's "
            "written approval in the ticket. Overnight sequences must leave a 60-minute buffer "
            "before the morning calibration window."
        ),
        ("queue", "priority"),
    ),
)


def load_documents() -> list[Document]:
    return list(DOCUMENTS)
