# Independent code-enabled evaluation, Jan 1, 2027

Two GPT-family ChatGPT coding agents independently received the exact task prompt and seven final near-normal experimental images, in separate restricted workspaces. Both had encountered different developmental pilots (not these final images, angle logs, authoring files or answers), so these are informed but label-blind evaluations, not naive first exposure to the optical phenomenon. Exact runtime model identifiers were not exposed by the hosting service; no specific GPT variant or flagship name is asserted.

For each shell operation, a restricted bubblewrap mount hid all other authoring and solution files; a seccomp filter in the shell denied socket, connect and related networking system calls to the shell and its descendants. Socket creation was verified to raise EPERM. The agents used only the isolated input files and code execution (web search used = 0), no external lookup. Both wrote regular answer files without seeing GT. The exact task verifier was executed by the author only after the answers had been saved. See the two audit/answer/grader-report files and their actual analysis scripts/results in `blind_run_1/` and `blind_run_2/`. The images are not duplicated under authoring; the scripts use the provided input assets.

| Run | First valid answer | Actual reward | View accuracy | Method |
|---|---:|---:|---:|---|
| 1 | 7 min 31 s | 1 | 6/6 | 43/50 spectral fit variants, 9/9 registered surface fit variants and 8/8 geometric consistency variants agreed with the submitted answer. |
| 2 | 3 min 07 s | 1 | 6/6 | Full-tile/subpatch directional CTF fitting, paired physical constraints, registration and amplitude-weighted checks. Selected hypothesis won 21/32 paired-profile configurations, 8/16 exact-model variants and 3/4 amplitude-weighted variants. |

Neither run is a model failure. The successful model solves are reported deliberately; the task has a meaningful, difficult real optical inversion and no broad tested texture shortcut, but both agents were able to derive or reuse appropriate physical reasoning. The first solver tried several weaker cross-region and cross-spectrum methods before converging. The second expressed moderate confidence about competing hypotheses. This evidence supports solvability and scientific challenge, **not** a claim that a flagship frontier model fails. The lower priority of scriptable physics tasks solved by frontier agents under the task design guide remains a limitation; reviewers should judge the task on the documented evidence rather than assume it meets the model-failure preference. No cherry-picking final image records or suppressing successful runs.

## Named model reproduction

The optional authoring-only `run_free_agent.py` provides a named free-model OpenRouter tool harness. It explicitly verifies live zero pricing, isolates all model Python tools in a network-disabled Docker container without GT, supports inline visual image inspection, retains actual tool traces and final public methodological explanation, and applies the exact verifier only after execution. API/rate-limit failures are reported as infrastructure failures, not model failures. This helper has been syntax checked but has not yet been run end-to-end: it requires Docker, an authorized API key, and a currently available named free multimodal model.

From the repository root:

```bash
python3 tasks/bio-cryoet-paired-tilt-001/authoring/run_free_agent.py \
  --task-root tasks/bio-cryoet-paired-tilt-001 \
  --model nvidia/nemotron-3.5-super-vl:free
```

The official Harbor 0.31.0 oracle/nop commands should also run on the maintainers' CI. We have verified the same entry points offline on the host, but local Docker/Harbor are not installed there.
