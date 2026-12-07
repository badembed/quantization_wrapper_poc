# UML class diagrams

## Public API and quantizers

[Rendered SVG](images/public-api.svg)

[`api.py`](../src/tico_poc/api.py) dispatches on the configuration type. A
`PreparedModel` holds a copy of the model and one active quantizer until
conversion succeeds.

```mermaid
classDiagram
    direction LR
    class PublicAPI["api.py"]
    <<module>> PublicAPI
    PublicAPI : prepare(model, config)
    PublicAPI : convert(prepared)

    class PreparedModel {
        +ToyModel model
        +quantizer
        +forward(x, trace)
    }
    class PTQConfig {
        +QuantSpec activation
    }
    class GPTQConfig {
        +QParams weight_qparams
        +BlockTrace trace
    }
    class PTQQuantizer {
        +prepare(model)
        +calibrate(model, x, trace)
        +convert(model)
    }
    class GPTQQuantizer {
        +inputs
        +prepare(model)
        +calibrate(model, x, trace)
        +quantize_weight(weight, inputs)
        +convert(model)
    }

    PublicAPI ..> PreparedModel : creates and finalizes
    PublicAPI ..> PTQConfig : selects PTQ
    PublicAPI ..> GPTQConfig : selects GPTQ
    PreparedModel *-- "1" ToyModel : model
    PreparedModel --> "0..1" PTQQuantizer : when prepared for PTQ
    PreparedModel --> "0..1" GPTQQuantizer : when prepared for GPTQ
    PTQQuantizer --> PTQConfig : config
    GPTQQuantizer --> GPTQConfig : config
    PTQQuantizer ..> QuantLinear : wraps blocks
    GPTQQuantizer ..> ToyModel : updates weights and weight_qparams
```

## Model, wrapper, and observer

[Rendered SVG](images/model-wrapper-observer.svg)

`ToyModel.forward()` still calls two blocks in sequence. Before PTQ they are
plain `nn.Linear` modules. After PTQ preparation each block is a `QuantLinear`
holding the original linear module from the copied model.

```mermaid
classDiagram
    direction LR
    class ToyModel {
        +ModuleList blocks
        +dict weight_qparams
        +forward(x, trace)
    }
    class TorchModule["torch.nn.Module"]
    class Linear["torch.nn.Linear"]
    class QuantLinear {
        +Linear module
        +FixedScaleObserver obs_act_out
        +QParams weight_qparams
        +Mode mode
        +forward(x)
        +freeze_qparams()
    }
    class Mode {
        CALIB
        QUANT
    }
    <<enumeration>> Mode
    class QuantSpec {
        +observer
        +float scale
        +int zero_point
        +make_observer()
    }
    class FixedScaleObserver {
        +float min_value
        +float max_value
        +int batches_seen
        +QParams qparams
        +collect(x)
        +freeze()
        +fake_quant(x)
    }
    class QParams {
        +float scale
        +int zero_point
        +fake_quant(x)
    }

    TorchModule <|-- ToyModel
    TorchModule <|-- Linear
    TorchModule <|-- QuantLinear
    ToyModel *-- "2" TorchModule : blocks
    ToyModel --> QParams : weight parameters by block index
    QuantLinear *-- "1" Linear : module
    QuantLinear *-- "1" FixedScaleObserver : obs_act_out
    QuantLinear --> Mode : mode
    QuantLinear --> "0..1" QParams : GPTQ weight parameters
    QuantLinear ..> QuantSpec : constructor policy
    QuantSpec ..> FixedScaleObserver : makes one per wrapper
    FixedScaleObserver --> QParams : publishes grid on freeze
```

An observer records an activation range during calibration. The current
observer uses the preset grid from `QuantSpec` when frozen. A wrapper may also
receive the weight grid already selected by GPTQ.
