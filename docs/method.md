# AWCT method

## Waveform-first formulation

Given synchronized PPG and ECG segments, AWCT predicts a continuous arterial blood pressure waveform of the same length. PPG contributes peripheral pulse morphology and ECG supplies cardiac electrical timing. The implementation uses two input channels and a single ABP target channel, each 250 samples long.

## Adaptive multiresolution representation

Separate PPG and ECG wavelet banks mix six candidate bases: `db4`, `db6`, `sym4`, `sym6`, `coif3` and `bior3.5`. Dilated, reflect-padded filters generate full-length `[A5, D5, D4, D3, D2, D1]` streams without temporal downsampling. An eight-feature segment descriptor feeds an 8→32→6 selector and a softmax over candidate bases. The mixture weights depend on the current input segment.

A shared Conv1D patch embedding maps each modality/scale stream into 64-dimensional tokens, with kernel 25, stride 5 and padding 12. A 250-point segment produces 50 tokens per stream. Learned modality and scale embeddings and sinusoidal position encodings retain the origin of each token.

## Attention and routing

The encoder applies three operations:

1. Temporal self-attention within each modality/scale stream.
2. Bidirectional PPG↔ECG attention at matching wavelet scales.
3. Self-attention across all six scales within each modality and patch position.

The temporal and scale encoders each use one pre-normalized Transformer layer, four heads, a 256-dimensional feed-forward network, GELU and dropout 0.2. A small sigmoid MLP assigns one gate to each of 12 modality/scale streams. Their weighted sum is normalized by the total gate mass before decoding.

## Decoder and objective

A shared transposed-convolution/refinement trunk feeds a wider-kernel base head and a narrower-kernel detail head. Their sum is the ABP reconstruction. A pooled auxiliary BP head supplies training supervision; reported BP endpoints come from the reconstructed waveform, using its maximum (SBP), minimum (DBP) and mean (MAP).

The original objective combines waveform MAE + RMSE, fixed-db4 multiresolution L1 error, first-difference L1 error, waveform-derived endpoint error and auxiliary BP-head error. The weights are respectively 1.0, 0.25, 0.10, 0.25 and 0.40. The endpoint term adds an SBP/DBP L1 term and a separate MAP L1 term.

The implementation is preserved in the two source notebooks; the command-line runner adapts paths without rewriting these scientific operations. This method description draws on the supplied manuscript's introduction and modeling sections and is checked against the released implementation.
