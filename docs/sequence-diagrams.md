# UML sequence diagrams

## PTQ on both blocks

[Rendered SVG](images/ptq-sequence.svg)

Run `uv run tico-poc ptq` to follow this sequence. Each block has its own
observer, even though the two observers are created from the same
`QuantSpec`.

```mermaid
sequenceDiagram
    participant C as CLI
    participant A as Public API
    participant P as PreparedModel
    participant T as PTQQuantizer
    participant M as ToyModel copy
    participant B as QuantLinear
    participant O as FixedScaleObserver

    C->>A: prepare(model, PTQConfig)
    A->>T: prepare(model)
    T->>M: Copy model and wrap L0 and L1
    T-->>A: Wrapped ToyModel
    A-->>C: PreparedModel with PTQQuantizer

    loop Each calibration sample
        C->>P: prepared(x)
        P->>T: calibrate(model, x)
        T->>M: forward(x)
        loop L0 then L1
            M->>B: forward(current input)
            B->>B: Compute Linear output
            B->>O: collect(output)
            B-->>M: Original output
        end
        M-->>T: Floating-point output
        T-->>P: Floating-point output
        P-->>C: Floating-point output
    end

    C->>A: convert(prepared)
    A->>T: convert(model)
    T->>T: Verify both observers have samples
    loop Each block
        T->>B: freeze_qparams()
        B->>O: freeze()
        O-->>B: Activation scale and zero point
        B->>B: Switch to QUANT
    end
    T-->>A: Converted ToyModel
    A->>P: Clear the active quantizer
    A-->>C: Converted ToyModel

    C->>M: forward(0.700)
    loop L0 then L1
        M->>B: forward(current input)
        B->>O: fake_quant(Linear output)
        O-->>B: Output snapped to the activation grid
        B-->>M: Fake-quantized output
    end
    M-->>C: 0.500
```

For this demo, `L1` receives `0.630` during calibration and `0.500` after
conversion.

## Separate GPTQ and PTQ

[Rendered SVG](images/separate-sequence.svg)

Run `uv run tico-poc separate` to see the boundary between the two stages. The
handoff is a model with rounded weights and a `weight_qparams` entry for each
block.

```mermaid
sequenceDiagram
    participant C as CLI
    participant A as Public API
    participant P as PreparedModel
    participant G as GPTQQuantizer
    participant T as PTQQuantizer

    rect rgb(235, 245, 255)
        Note over C,G: Weight-only GPTQ stage
        C->>A: prepare(model, GPTQConfig)
        A->>G: prepare(model)
        G-->>A: Copy with plain Linear blocks
        A-->>C: PreparedModel with GPTQQuantizer
        loop Each calibration sample
            C->>P: gptq(x)
            P->>G: calibrate(model, x)
            G->>G: Store a detached copy of x
        end
        C->>A: convert(gptq)
        A->>G: Quantize weights and replay L0 then L1
        G-->>A: weight_model with weight_qparams
        A-->>C: weight_model
    end

    rect rgb(235, 250, 242)
        Note over C,T: PTQ activation stage
        C->>A: prepare(weight_model, PTQConfig)
        A->>T: Wrap blocks with their GPTQ weight parameters
        A-->>C: New PreparedModel with PTQQuantizer
        loop Each calibration sample
            C->>P: ptq(x)
            P->>T: Run both blocks and observe their outputs
        end
        C->>A: convert(ptq)
        A->>T: Freeze the activation observers
        A-->>C: Model ready for fake-quantized inference
    end
```

## Inside GPTQ conversion

[Rendered SVG](images/gptq-replay.svg)

The current stub receives the sample activations for the current block. It
rounds weights on a fixed grid and replays the block so its outputs become the
next block's inputs. For the sample `0.700`, the first weight moves from
`0.9` to `1.0`, so the replay passes `0.700` to `L1`.

```mermaid
sequenceDiagram
    participant G as GPTQQuantizer
    participant Q as QParams
    participant F as torch.nn.functional.linear
    participant M as ToyModel

    Note over G: Start with the captured inputs to L0
    loop L0 then L1
        G->>G: quantize_weight(block.weight, inputs)
        G->>Q: fake_quant(weight)
        Q-->>G: Rounded weight on the fixed grid
        loop Each input to the current block
            G->>F: linear(x, rounded weight, bias)
            F-->>G: Current block output
        end
        G->>G: Use all outputs as the next block inputs
    end
    G->>M: Copy rounded weights and save weight_qparams
    G->>G: Clear captured inputs
```
