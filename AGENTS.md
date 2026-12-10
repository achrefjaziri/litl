# Repository instructions

## Scope and workflow
- Read docs/DESIGN.md, docs/LADDER.md, and docs/PROGRESS.md first.
- Implement only the requested step and touch only requested files.
- Preserve unrelated work; do not introduce unrequested abstractions.
- Do not implement future ladder steps ahead of authorization.
- Write or update control docs before implementing affected code.
- Keep each step ready for one diff review and one commit.
- Do not commit unless the user requests it.
- Mark a step complete only after its required checks pass.

## Failures and tests
- Fail loudly with actionable errors for invalid inputs or contracts.
- Never use silent try/except fallbacks or swallow import errors.
- Detect an absent optional dependency explicitly; broken imports must fail.
- Use try/finally for resource cleanup, including exceptional exits.
- Never weaken, skip, or delete tests merely to make them pass.
- Test specified failure modes as well as successful behavior.
- Keep CPU smoke tests deterministic and independent of network access.

## Architecture and typing
- Preserve the locked slot boundaries and LoopDriver ownership.
- Never pass raw framework tensors across slot boundaries.
- Use plain Python, NumPy, or Pydantic values at boundaries.
- Keep framework dependencies optional and imports lazy.
- Use capability subsets, never a linear capability ranking.
- Do not put class-level defaults on Protocol definitions.
- Read optional plugin flags via getattr with explicit defaults.
- Every # type: ignore[code] needs an explicit code and justification comment.
- Confine justified type ignores to third-party boundaries.
- Never relax strict typing or ignore errors in litl modules.

## Research fidelity and completion
- Derivative hooks use torch.autograd.grad(..., create_graph=True), never backward().
- Detach and free hook graphs/probes before probe() exits; remove handles in finally.
- Preserve parameter .grad tensors and post-step weights bit-identically on CPU.
- Before Steps 10 and 14, paste exact defaults from pinned EpiGen repo configs.
- Follow fidelity/health gates and the local open-weight Track C teacher constraint.
- Always run make check before finishing; report failures honestly.
