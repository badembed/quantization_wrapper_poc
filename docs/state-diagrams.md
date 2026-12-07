# UML state diagrams

## One `QuantLinear` and its output observer

[Rendered SVG](images/quant-linear-states.svg)

Run `uv run tico-poc observer` to see the transition. The observer tracks the
range only during calibration. The project uses an INT8 grid and returns the
fake-quantized value as a floating-point tensor.

```mermaid
stateDiagram-v2
    state "CALIB with no samples" as Empty
    state "CALIB with observations" as Observed
    state "QUANT with frozen parameters" as Frozen

    [*] --> Empty : create wrapper and observer
    Empty --> Observed : forward collects a sample and returns its output
    Empty --> Empty : freeze_qparams raises before calibration
    Observed --> Observed : forward collects another sample
    Observed --> Frozen : freeze_qparams succeeds
    Frozen --> Frozen : forward applies fake quantization

    note right of Frozen
      The observer uses the preset scale and zero point.
      The observed range remains available for inspection.
    end note
```

## Model preparation and conversion

[Rendered SVG](images/prepared-model-states.svg)

After a successful `convert()`, the public API clears the attached quantizer.
The converted model can run normally through `forward()`. In `separate`,
the returned GPTQ model is the input to a new PTQ preparation.

```mermaid
stateDiagram-v2
    state "Model passed to prepare" as Source
    state "PreparedModel with active quantizer" as Prepared
    state "Converted model" as Converted

    [*] --> Source
    Source --> Prepared : prepare creates a copy
    Prepared --> Prepared : calibration records data
    Prepared --> Converted : convert succeeds and clears the quantizer
    Converted --> Converted : forward runs the model
```
