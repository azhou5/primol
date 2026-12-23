# Precomputed Offline LLM Caches

Precomputed Claude Opus 5.5 (`--directional_flip`, `K = 3` self-consistency passes) substructure polarity pools for all public benchmarks (`admet_slcc30/`, `cyp_35_25_40/`, `egfr_a431/`). These allow offline reproduction of all public PRIMOL-LLM and PRIMOL-Random runs without making live API calls.

Each split provides two JSON files keyed by training SMILES:
- `*_paired.json`: molecules with at least one `+1` and one `-1` unanimous substructure (used for PRIMOL-LLM contrastive supervision; raw favorable/unfavorable judgments are sign-inverted for `Y = 0` anchors).
- `*_all_entered.json`: all fragmentable training molecules entered into caching (used to construct the marginal-matched PRIMOL-Random negative control).

ReFRAME caches are omitted because they contain ReFRAME compound SMILES; regenerate them locally after running `data/reframe/prepare_reframe.py` via `primol cache-llm --preset reframe_macrophage ...`.
