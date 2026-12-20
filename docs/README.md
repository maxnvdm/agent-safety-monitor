# Durable project knowledge

| Need                                          | Source of truth                                                   |
| --------------------------------------------- | ----------------------------------------------------------------- |
| Purpose, pipeline, operation, and limitations | [`../README.md`](../README.md)                                    |
| Detailed code map, constraints, and commands  | [`../CLAUDE.md`](../CLAUDE.md) and [`../AGENTS.md`](../AGENTS.md) |
| Benchmark operation and dataset extension     | [`../benchmark/README.md`](../benchmark/README.md)                |
| Multi-agent ownership and handoffs            | [`agents/coordination.md`](agents/coordination.md)                |

Create `docs/decisions/NNNN-short-title.md` when a security, data-model, API,
or evaluation choice has long-lived consequences. Record context, decision,
alternatives, consequences, status, date, and issue/PR links. Create
`docs/plans/<issue>-short-title.md` only for work that spans multiple sessions.

Keep claims evidence-based. Synthetic fixtures may be committed; real session
logs, transcripts, tokens, user paths, and secrets may not. Document changes to
detection semantics alongside scorer and API changes.
