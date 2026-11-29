# Neuron-telemetry prompt corpus

One prompt per `.txt` file, consumed in filename order by `tools/neuron_capture.sh`.
Plan: [`docs/research/qwen36-neurons-harness.md`](../../docs/research/qwen36-neurons-harness.md).

## Naming

```
<NN>-<category>__<slug>.txt
 01-reasoning-puzzle__twelve-coins.txt
 23-keyword-rich-coral-reef__a.txt
```

- `<NN>` — zero-padded numeric order; ascending, unique. This is the run order.
- `<category>` — one of `reasoning-puzzle`, `multi-step-math`, `code-debug`, `adversarial`,
  `sudden-insight`, `keyword-rich`. For `keyword-rich` the topic is appended:
  `keyword-rich-<topic>` (the extractor groups those prompts into one keyword class).
- `<slug>` — short, lowercase, `[a-z0-9-]`.

The harness refuses to run if a file does not match the pattern, if a category is unknown, if
two files share an order number, or if the numeric prefixes do not ascend in name order.

## Contents

| order | category | prompts | purpose |
| --- | --- | --- | --- |
| 01–05 | reasoning-puzzle | 5 | sustained deduction; expect long think phases |
| 06–10 | multi-step-math | 5 | arithmetic chains; failure/correction moments |
| 11–15 | code-debug | 5 | diagnosis; "aha" and dead-end moments |
| 16–18 | adversarial | 3 | impossible/contradictory prompts to provoke confusion |
| 19–22 | sudden-insight | 4 | lateral puzzles to provoke epiphany |
| 23–30 | keyword-rich | 8 (4 topics × 2) | dense, repeated vocabulary for per-class statistics |

Current totals: 30 prompts, 6 categories, 9495 bytes of prompt text.

## Adding a prompt

Drop a correctly named `.txt` in this directory; keep it 1–5 sentences and self-contained (no
references to other prompts). Re-number rather than duplicate an order prefix. Run
`tools/neuron_capture.sh --dry-run` to confirm the corpus still parses.

## Judging a captured session

`<runs>/<run>/<session>/reply.txt` is the detokenized reply (reasoning then content). Annotate it
by writing `<session>/events.json`, a list of:

```json
[{"position": 128, "class": "confusion"},
 {"position": 441, "token_id": 1601, "class": "keyword", "keyword": "coral-reef"},
 {"position": 512, "class": "epiphany"}]
```

`class` is one of `confusion`, `epiphany`, `keyword`. Address a token by `position` (preferred)
and/or `token_id`; `keyword` names the topic class for `keyword` events and defaults to the
prompt's own keyword when the corpus file has one. Positions are the `position` field in
`session.jsonl`; the harness leaves `events.json` as `[]`.

Then: `python3 tools/neuron_extract.py <runs>/<run>` — it writes `extract-summary.md` in the run
directory.
