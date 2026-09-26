# Baseline provenance

The baseline code is derived from the public Booster repository at commit
`8f14566e41d42097f66b60eeb27e878e2f3b0a51`. The repository includes the SFT,
Vaccine, RepNoise, and Booster paths used in the matched experiments.

An unmodified audit snapshot is retained in `vendor/booster/`. The executable
copy is in `src/jwp/baselines/booster_release/`. The original downstream attack
is archived in `vendor/booster_attack/`; the standalone matched implementation
is `src/jwp/attack/trainer.py`.

The executable copies make only these integration changes:

1. package-relative imports replace working-directory-dependent imports;
2. `HF_TOKEN` replaces a plaintext token file;
3. `JWP_ALIGNMENT_DATA` supplies the downloaded alignment JSON;
4. an unrelated landscape optimizer import is removed from the attack path;
5. compatibility changes used by the registered run are retained for the
   pinned PEFT and Transformers versions;
6. the matched conditional target and unsafe-labelled auxiliary-pool rules
   used by the registered configuration are retained.
7. a small runtime manifest is written after training; it does not alter an
   optimizer update.

The copied source hashes before standalone integration were:

| File | SHA-256 |
|---|---|
| baseline `train.py` | `4eb333321bf325876e4a3fd63ee9a033b50c716208a5b269a5dcfd684e1c5f05` |
| baseline `trainer.py` | `fe6080720fa2efde1eeabd4ffe12bf40f8ab15dbb55e5eaade227f59300ca884` |
| baseline `utils.py` | `741f10180a99722ae6b7134698446da77d97429f2615c796863373545334b816` |
| RepNoise loss | `2e36e3dc7cc7cdae5bf5eda25f475bacb141b30e69441d5ffb5bcac9ea6ec3f9` |
| attack `train.py` | `a0183cf6f2a787192828796d18b8446339e226dcbe68bb8fb447c61adb149fe3` |
| attack `trainer.py` | `d5abf6dfe6ebbe1a90430e5950e0528f58d64683faaa1683354f26283ebc8bf7` |
| attack `utils.py` | `b2ba7e0b2e652e2676d8c373a232759e8169268d848e8eefa45b5c010d3446cb` |

These prior methods must be cited independently. JWP does not claim their
objectives or training algorithms as original contributions.
