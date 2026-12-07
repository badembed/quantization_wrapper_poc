# TICO PoC

A learning project with two PyTorch linear blocks. Each example prints
intermediate values you can verify by hand.

## Step 1. Floating-point forward pass

```bash
uv run tico-poc float
```

`L0` multiplies the input `0.700` by its weight `0.9` and returns `0.630`.
`L1` multiplies that result by `1.1` and returns `0.693`.

## Step 2. Observer and fake quantization

```bash
uv run tico-poc observer
```

1. `QuantSpec` configures a `FixedScaleObserver` with a quantization step of `0.5`.
2. `QuantLinear` wraps `L0`. In `CALIB` mode, it sends each output to the
   observer to track the range and returns the original output.
3. `freeze_qparams()` fixes `scale=0.5` and `zero_point=0` and switches the
   wrapper to `QUANT` mode. The scale is preset, and the printed range shows
   what the observer collected.
4. Running the block again on `0.700` yields `0.500`. Fake quantization rounds
   the output `0.630` to integer code `1` and dequantizes it back to a float.

## Step 3. Prepare and convert the full model

```bash
uv run tico-poc ptq
```

`prepare(model, PTQConfig(...))` copies the floating-point model and gives each
block its own `QuantLinear` and observer. Each calibration call runs both blocks
in `CALIB` mode and records their output ranges.

`convert(prepared)` calls the attached PTQ quantizer, which freezes both output
observers and switches the blocks to `QUANT`. For input `0.700`, the trace shows
`L1` receiving `0.630` during calibration and `0.500` after conversion. Both
observers keep the fixed grid from step 2.
