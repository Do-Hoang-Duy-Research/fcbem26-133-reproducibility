# Synthetic data

The small CSV and larger in-memory demonstrations are generated from scratch by `generate_fixture.py` with explicit seeds. No operational file is read. Identifiers begin with SYN_ and dates are artificial day-only values in 2035. No GPS, exact timestamps or linkage keys are included.

The small CSV has 512 rows. The full policy profile has 22,707 rows solely to exercise the unchanged study-specific function dimensions; its values and distributions have no empirical meaning. The seeds and formulas are reproducible. Synthetic outputs are demonstrations, not research findings.
