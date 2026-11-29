# Prompt versions

`*_v1.txt` are the production role prompts. `*_ambiguous_v1.txt` implement MAST fault
class (a), specification / system design: the **output contract is kept** (same JSON keys),
but the role, the meaning of each field, the scale semantics and every rule are removed.

Keeping the contract is deliberate. If the ambiguous prompt also broke the JSON format,
class (a) would collapse into "parse failure + dropped message". It would then be
confounded with class (b), and a surface heuristic could detect it trivially. With the
contract kept, class (a) measures what the proposal names: a poorly specified agent role.

Every prompt file is SHA-256 hashed into `prompts.lock.json`. `tests/test_prompt_lock.py`
fails if a prompt changes without the lock being regenerated
(`python -m src.llm.prompt_lock --update`). Record every regeneration in the decision log.
