# Source-aware evaluation of benthic foraminifera recognition

This local release candidate contains a CPU example for the detector-score contrasts and the specimen-level cascade results reported in the manuscript.

## Quick start

Run with Python 3.10 or newer. No third-party Python dependencies are needed.

    python reproduce.py

The script recomputes the protocol gaps and their sample standard deviations from frozen per-run AP, and the mean fixed-budget gain from the three primary panel scores. It also recomputes the complete-record agreements for both protocols and the source-disjoint chamber-count loss from per-instance categorical outputs. Agreement includes matching explicit indeterminate and inapplicable states.

## Inputs and provenance

- data/protocol_results.json contains detector AP values by seed and panel.
- data/exposure_results.json contains the fixed-budget AP gains by panel.
- data/cascade_options.jsonl.gz contains the scored categorical options and frozen match outcomes, with surrogate row IDs. Missing reference fields are masked. A present null represents an inapplicable field. The morphology references are machine-derived pseudo-references.
- Original input images and annotations are available from Plavetic et al., Forams-detect v5, https://doi.org/10.5281/zenodo.17608881 (CC BY 4.0).

This example reconstructs the numerical contrasts from archived AP values. Recomputing AP from detector boxes and regenerating dataset splits require separate inputs and workflow code. Those components and the distribution terms for model weights are pending verification.
