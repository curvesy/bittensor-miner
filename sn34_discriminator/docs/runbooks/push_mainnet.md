# Mainnet Push Runbook

Use `gascli d push`. Do not implement a custom uploader.

1. Confirm package hash.
2. Confirm benchmark gates.
3. Confirm wallet and hotkey.
4. Confirm netuid `34`.
5. Confirm vertical.
6. Confirm rollback package for non-first push.
7. Push manually.
8. Record `submissions_used` and `submissions_max`.
9. Poll with `gascli d perf`.
10. Write post-push report.

