# Package Preflight Runbook

Run before every benchmark and every push candidate.

1. Validate required files.
2. Validate `model_config.yaml`.
3. Static-parse `model.py` imports and blocked calls.
4. Run offline load with empty cache.
5. Run uint8 batch tests for batch sizes `1`, `2`, `4`, and `8`.
6. Check no NaN and no Inf.
7. Run logit parity when a training model exists.
8. Run GASBench debug.
9. Run GASBench small before push.

