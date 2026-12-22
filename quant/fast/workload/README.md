# Interactive workload

Use one frozen draw to compare loaded Basalt servers. Read the waits for
**chat.1, chat.2 and chat.3** individually before interpreting the rest.
For just those three calls add `--suite opening` to the plan command.
[Native parity](../engine.md#check-parity-then-measure) and
[cold startup](../../../startup/README.md) have separate controls.

## Quick start

Plan from the repository root before renting a GPU. Use Python 3.9+ with
`tokenizers`, or prefix the first Python command with
`uv run --no-project --with tokenizers==0.22.2`. The first full draw downloads
72 MB via curl to `~/.cache/ds41-workload` (override with `--cache DIR`).
Later draws check the pinned files locally. No personal history is used.

```bash
work=$(mktemp -d)
bench=quant/fast/workload
python3 -B "$bench" plan "$work/plan.json"
python3 -B "$bench" run "$work/plan.json" "$work/base" --label base --port 8080
# Change to the candidate with equivalent warm-up and initial cache state.
python3 -B "$bench" run "$work/plan.json" "$work/test" --label test --port 8080
python3 -B "$bench" compare "$work/base" "$work/test"
```

Replace the example labels with build digests and settings. Keep hardware,
placement, KV and drafting logs beside the results. Use the same quiet
machine, alias and transport for both runs. Point the port at guest loopback
or a local SSH tunnel. For guest-local timing, copy this directory and the
plan to private scratch. Run and compare require only the standard library.
The runner leaves the server running.

## Spend only what the decision needs

The ten calls cover three ordinary questions in one thread, three steps
of web research, two steps of an edit and two visits to a longer thread.
The [G4 smoke test](../../results/workload.json) took 65–68 seconds per
loaded run with plain decoding. On the first draw, visible text arrived
after 7.45, 0.93 and 0.80 seconds. These timings exclude VM and engine startup.

| Question | Option |
|---|---|
| Did one path regress? | Add `--suite opening`, `web`, `edit` or `resume` to **plan**. Use `--seed N` to reproduce a routine's slice with the same split. Otherwise a plan draws a random seed. |
| Is the mixed workload faster? | Use the ten-call routine with the same plan on both builds. **Run** stops at 300 seconds after readiness unless given `--budget SECONDS`. There are no automatic retries. |
| Did the switch hurt? | On one build, use the same label and plan. Add `--together` to the control **run**. Use `compare CONTROL SWITCHED --switch` for the return after three intervening web calls. |
| Does longer history fit? | Add `--history 129024` or `--history 260096` to **plan**. This targets the total input at resume.read within 1,024 tokens (default 20,480). Allow room for the follow-up, output and a larger time budget. |
| Would a promising gain transfer? | Pair one fresh `plan --holdout` if it can change the decision. Whole conversation trees, article titles and repositories stay in disjoint pools across seeds. Reserve the holdout for validation. |

**Compare** requires matching plans, payloads, prompt lengths and order
(except the explicit switch test). It recomputes elapsed-time savings
omitting each conversation, without rerunning anything. This detects a
fragile ranking but cannot undo earlier cache effects. Check changed
outputs and opening regressions. `--minimum PERCENT` sets the saving worth
pursuing (default 5%). It has no statistical confidence interpretation.

Read `result.json` for cache counts, prefill, decode, reasoning and draft
metrics. The printed `text_ms` and `tool_ms` correspond to `first_visible_ms`
and `tool_ready_ms`. They measure time to nonblank answer text and tool
completion, including queueing. Gaps measure visible chunks in ms,
which can contain several tokens. For token delivery, use `run --token-gaps`
on both sides. This requests log probabilities without alternatives. Positions
in the same SSE event share a timestamp, including tool arguments. Read
`delivered_positions` alongside `p95_token_delivery_ms` in the result.
The run and comparison tables label token gaps `tok_p95` and `tok p95`.
A stop token may count toward usage without being delivered.
Exit 2 flags truncation or failed content
checks. Incomplete runs cannot be compared. Review `replies.jsonl` for
semantic quality. Keep plans, replies and run directories outside Git.

## Inputs and checks

[Source pins](cases.py) include the [public Codex instructions and interface guide](https://github.com/openai/codex/tree/ad29dc197acc3e38c27f01969b6826214825e188/codex-rs).
Clients share a common prefix and have different reference sections. The
first request includes roughly 13–14K input tokens with the Codex-style prefix.
Development and holdout respectively have 140 and 61 eligible chat trees,
324 and 116 articles, and 145 and 32 edits. Rotate the seed between
decisions. A single draw cannot estimate the frequency of real tasks.

The planner estimates lengths with the repository's DeepSeek encoder and
[1214 tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
Use the server's actual counts. Greedy generation defaults to thinking off.
`plan --effort low` includes reasoning in the output allowance.

* **Opening** checks visible, finished replies to the first three user
  turns of a reviewed English [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1) branch.
* **Web** checks search and page calls, a sourced fact and its URL.
  **Resume** reads a history of five or more lookups, then retrieves
  another fact from the first page. Both use [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/)
  by Rajpurkar and colleagues (CC BY-SA 4.0), with reordered Wikipedia excerpts.
* **Edit** checks a path and an exact block replacement in a public
  [V4 Flash SWE-bench diff](https://huggingface.co/datasets/fxiao0369/deepseek-v4-flash-swebench-replay).

Assistant history and tool results are fixed. Action steps force the tool
name. No generated action executes or changes later inputs. This tests
serving latency and basic output structure. If a chat asks for a search,
its tool time cannot stand in for visible text. The validation draw caught
this and a missed retrieval. Keep those flags when reporting results.
Run `quant/check` offline.
