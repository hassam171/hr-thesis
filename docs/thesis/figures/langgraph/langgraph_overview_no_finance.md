# LangGraph Overview (No Finance)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
    __start__([<p>__start__</p>]):::first
    intent(intent)
    auth(auth)
    slot_check(slot_check)
    leave(leave)
    resume(resume)
    bias(bias)
    explain(explain)
    correction(correction)
    hr_pipeline(hr_pipeline)
    project(project)
    general(general)
    scoring_fanout(scoring_fanout)
    parallel_weight(parallel_weight)
    parallel_extract(parallel_extract)
    scoring(scoring)
    route_intent(route_intent)
    __end__([<p>__end__</p>]):::last
    __start__ --> intent;
    auth -. &nbsp;end&nbsp; .-> __end__;
    auth -.-> slot_check;
    intent --> auth;
    parallel_extract --> scoring;
    parallel_weight --> scoring;
    route_intent -.-> bias;
    route_intent -.-> correction;
    route_intent -.-> explain;
    route_intent -.-> general;
    route_intent -.-> hr_pipeline;
    route_intent -.-> leave;
    route_intent -.-> project;
    route_intent -.-> resume;
    route_intent -.-> scoring_fanout;
    scoring_fanout --> parallel_extract;
    scoring_fanout --> parallel_weight;
    slot_check -. &nbsp;end&nbsp; .-> __end__;
    slot_check -. &nbsp;route&nbsp; .-> route_intent;
    bias --> __end__;
    correction --> __end__;
    explain --> __end__;
    general --> __end__;
    hr_pipeline --> __end__;
    leave --> __end__;
    project --> __end__;
    resume --> __end__;
    scoring --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc

```
