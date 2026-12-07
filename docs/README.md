# TICO PoC architecture diagrams

These diagrams describe the current PoC through step 4. The models and inputs
are small enough to follow with the corresponding CLI demos.

| Diagram | What it shows | Demo |
| --- | --- | --- |
| [Class diagrams](class-diagrams.md) | The public API, the quantizers it dispatches to, and the objects inside a wrapped block. | `uv run tico-poc ptq` |
| [Sequence diagrams](sequence-diagrams.md) | Model preparation, PTQ calibration, and the separate GPTQ-to-PTQ handoff. | `uv run tico-poc separate` |
| [State diagrams](state-diagrams.md) | The lifetime of a prepared model and the switch from collecting activations to fake quantization. | `uv run tico-poc observer` |

## Rendered images

- Classes: [public API and quantizers](images/public-api.svg),
  [model, wrapper, and observer](images/model-wrapper-observer.svg).
- Sequences: [PTQ](images/ptq-sequence.svg),
  [separate GPTQ and PTQ](images/separate-sequence.svg),
  [GPTQ replay](images/gptq-replay.svg).
- States: [QuantLinear](images/quant-linear-states.svg),
  [prepared model](images/prepared-model-states.svg).
