# Precision

- [Muse Glimmer 1.5](museglimmer.md): NVFP4 and dense STQ (`PAIR1`) weights, decode and prompt roundings, KV caches, and quality against its BF16 reference.
- [How quality is measured](quality.md): the suite in brief, greedy identity and wikitext KLD.
- [Quality suite](quality-suite.md): the quality measure. A stored BF16 reference on chat conversations, scored by KLD, top-1
  and PPL ratio with conversation-bootstrap error bars, paired A/B and a smoke slice.
