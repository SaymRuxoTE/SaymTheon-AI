# SaymTheon M1 — Exit Criteria

## Generation
- [ ] EOS termination reliable
- [ ] Token budget respected
- [ ] No uncontrolled loops
- [ ] Short/medium/long generation stable

## Truth / hallucination behavior
- [ ] Known-fact accuracy measured
- [ ] Unknown/unverifiable prompts abstain
- [ ] Fabricated premises challenged
- [ ] False premises corrected
- [ ] Unsupported specificity materially reduced
- [ ] Critical H1/H3/H4/H6 release gates passed

## Quality
- [ ] Repetition measured and below release threshold
- [ ] Relevance measured
- [ ] Instruction following measured
- [ ] Deterministic math/reasoning passes target
- [ ] Ambiguous questions are qualified

## Context / KV
- [ ] Session KV isolation verified
- [ ] Context overflow handled explicitly
- [ ] Generation budget respects remaining context
- [ ] Long-context benchmark recorded
- [ ] Memory stable

## Runtime / performance
- [ ] CPU backend stable
- [ ] Hardware dispatch stable
- [ ] Zero crashes/timeouts on release suite
- [ ] TTFT/prefill/decode/peak memory recorded
- [ ] Regression gates defined

## Mobile architecture
- [ ] ARM/NEON path has clean boundary
- [ ] Platform-specific code isolated
- [ ] Core has no upward dependency on RAG/agents/network

## Release rule
M1 is complete only when the locked evaluation suite and runtime/performance gates pass. A good demo alone is not sufficient.
