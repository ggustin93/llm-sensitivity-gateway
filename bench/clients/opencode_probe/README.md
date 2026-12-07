# OpenCode probe: what a coding agent sends to an OpenAI-compatible gateway

Points OpenCode at a local mock server that logs the shape of each request (stream flag, tool count,
roles, content types) and answers "ok". Nothing leaves the machine; the prompt uses fictional data.

## Run (from this folder)

```sh
python3 -I mock.py "$PWD/requests.jsonl" &
perl -e 'alarm 90; exec @ARGV' opencode run --standalone -m mock/test "Résume le fichier clients.csv pour marc.peeters@mail.be"
kill %1; cat requests.jsonl
```

OpenCode may stop with "Compaction summary did not match the required template": the mock's "ok"
answer causes it, not the request shape.

## Result (OpenCode v2.1.3, 03/11/2026)

| Request | `stream` | Tools | Likely |
|---|---|---|---|
| 1 | true | 0 | session title |
| 2 | true | 13 (edit, glob, grep, question, read, shell, skill, subagent, todowrite, webfetch, websearch, write, …) | agent turn |
| 3 | true | 13 | agent turn |

All message content was plain strings. Under the v1 rules every request classified L2/L3 is refused
(stream, and tools on agent turns). See "Streaming and tool calls" in `docs/spec.md`.
