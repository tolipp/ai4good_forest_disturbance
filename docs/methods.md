# Models and predictions

## Workflow

Satellite and weather observations → dated model inputs → seven class probabilities
→ event-alert counters → matching against annotated events → scores.

Models produce probabilities; fixed alert rules turn those into disturbance alerts.

## Original and fast baselines

The original statistical MLP reads the annotated center pixel from Sentinel-2. It
compares statistics of recent observations against observations around the same season
one year earlier. Its original loss and model implementation are unchanged.

`statistical_mlp_execution.yaml` changes batching and evaluator execution while preserving the original
batch size, sampling, loss, learning rate and ten-epoch duration. `statistical_mlp_fast.yaml` is a
different training recipe: batch 4096, validation batch 32768, twenty epochs, peak
learning rate 0.003, warm-up and cosine decay, fused optimization and bounded CUDA
graphs. A speed claim must identify which recipe, hardware and work were timed.

## Normal model

The crop is 15 × 15 pixels at 10 m spacing, with the labeled center at crop [7,7].
Each of 225 pixel histories shares a temporal encoder. Attention uses only observations
available at or before the query's acquisition timestamp: a recent 90-day window plus
30-day half-windows around the preceding one, two and three anniversaries. Every acquisition in the released dataset has a distinct timestamp at its location;
no averaging of observations is applied. Timestamps within one day remain distinct.

Spatial attention then mixes those 225 history representations. The center occurs once,
is explicitly distinguished from context, and supplies the classification output.
Labels and event ages are loss targets; they never enter the model's input features.
Only the original eligible S2 acquisition dates receive loss and evaluation predictions.

The training loss reweights the original recency-dependent loss by training-class
frequency. A warm-up/cosine schedule and fixed final epoch are used. Class weights are
computed from the current fold's training locations only. There is no additional loss
on neighboring pixels in this release.

## Hourly weather

The weather model adds one stream to the spatial stage. It uses the latest hourly
snapshot at or before each satellite acquisition and rolling summaries over past hours.
The weather stream shares temporal attention with the pixel streams, then contributes
one additional spatial token. It has no invented pixel coordinate.

The 27 snapshot features comprise ten physical quantities, ten validity flags, two
source flags, four calendar features and the age of the latest hour. Eight source
variables are temperature, dew point, precipitation, gust speed, the two wind vector
components and soil moisture at two depths. Wind speed and vapor-pressure deficit are
derived, giving ten physical quantities.

The 122 summary features contain ten statistics over six windows (6, 24, 168, 720,
2160 and 8760 hours), each paired with its valid-data fraction, plus time since a
20 m/s gust and whether such a gust is known. The statistics are maximum gust,
maximum/mean wind speed, mean/maximum temperature, mean/maximum vapor-pressure deficit,
precipitation sum and mean soil moisture at each depth. Fixed transformations are
used; no validation-derived normalization or climatology is fitted.

The original weather model takes 149 inputs per acquisition (27 + 122). The
three-year variant keeps those inputs in the same positions. It appends the ten
statistics and their coverage over 17,520 and 26,280 hours, followed by gust age
capped at 26,280 hours and a gust-presence flag. That gives 191 inputs (149 + 40 + 2).
The training cache computed these 42 features from the stored float32 hourly tokens.
Preparation reproduces that conversion, including rounding recovered gust speed to
four decimal places before testing the 20 m/s threshold.

These archives describe historical valid time, not the historical publication time
of the measurements. Past-only valid-time windows do not establish that the weather
would have been available in a real-time deployment. Results are retrospective.

## Sentinel-2-only comparison

The optical-only reader removes radar values, observation timestamps and presence
before constructing the model timeline. It retains the original targets and location
batch ordering. Both sensor encoders remain in the model so shared parameters have the
same seeded initialization; the unused radar encoder receives no supervision gradient.

## Paper ensemble

For each held-out fold, the paper takes the arithmetic mean of the class probabilities
from seeds 0, 1 and 2 of the same configuration, then applies that fold's alert filter.
All three models contribute at every observation. There is no division by training-class
weights at inference. `scripts.pool_seeds` and the nested evaluator implement this rule.

## Earlier consensus experiments

The following closest-member and class-weight-corrected rules belong to earlier
experiments, rather than the ensembles reported in the paper.

All members for a location come from its held-out fold. Each family uses seeds 0, 1
and 2, ordered explicitly. For each observation, the family rule chooses the pair with
the smallest L1 distance between probability vectors and averages that pair. Mixed
consensus chooses the triple with the smallest sum of pairwise L1 distances among the
six members. Fixed lexicographic member order resolves exact ties.

After selecting and averaging, divide by the exact saved training-class weights and
renormalize once. This is a fixed predictor change motivated by the training loss;
it is not a calibrated-probability guarantee and does not change alert thresholds.
Every family member must have the same saved class weights. No labels or validation
scores choose members. Family consensus needs three model forwards; mixed consensus
needs all six, even though only three outputs are finally averaged.

The original primary mixed comparison averages the two already-corrected family
consensus vectors. Its correction order differs from averaging all six first. It is
preserved alongside the secondary mixed rule and simple-mean controls.
