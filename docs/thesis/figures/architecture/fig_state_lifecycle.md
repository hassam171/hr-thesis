# fig_state_lifecycle

```mermaid
graph LR
  U[User Message] --> I[Intent And Slots]
  I --> A[Auth Check]
  A -->|Denied| E1[End Access Denied]
  A -->|Allowed| S[Slot Check]
  S -->|Missing| E2[End Ask Missing Inputs]
  S -->|Ready| R[Route Intent]
  R --> G[Domain Nodes]
  G --> X[Update Agent State]
  X --> O[Compose Response]
  O --> P[Persist DB And Artifacts]

```
