# fig_failure_handling_flow

```mermaid
graph TD
  START([START]) --> RUN[Run Graph Nodes]
  RUN --> OK{Node success?}
  OK -->|Yes| NEXT[Continue to next edge]
  OK -->|No, handled in node| DEG[Return degraded/controlled response]
  OK -->|No, unhandled exception| TOP[Top-level exception handler]
  TOP --> SAFE["Something went wrong. Please try again."]
  DEG --> END([END])
  NEXT --> END
  SAFE --> END

```
