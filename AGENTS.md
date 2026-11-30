# CrossroadNLOS repository guidance

This is an external Chrono application and NLOS experiment source package, not the full Chrono repository.

- Preserve third-party licenses and file copyright notices.
- Keep historical result JSON unchanged; generated experiments go to outputs/.
- Verify saved metrics with python scripts/report_results.py.
- Do not include datasets, weights, build products or credentials by default.
- Distinguish syntax checks from rendering, training and C++ build verification.
- Do not invent metrics or claim simulation results demonstrate real-device performance.
- Work on a branch and ask before pushing directly to main.
