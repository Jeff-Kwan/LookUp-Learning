# Quest 4 — Learning in Deep LCL

[Quest 3](QUEST3.md#closing-proposal--unified-deep-lcl) ends with the proposal
for Unified Deep Lookup–Count–Lookup (UD-LCL). Quest 4 starts by implementing
and testing it. The investigation asks when a network that grows discrete
modules can learn useful residual computation, and how to tell whether each
bank contributes to classification.

## Step 12.f — Test the unified residual stream

UD-LCL embeds the input with a trainable Unary–Count projection. It carries
an integer count vector and a shared vote mass. Each residual bank reads
the stream through trainable 16-entry CountQuant LUTs and adds its votes and
published width to the stream. A constructive classifier reads the final
stream. Depth includes the classifier, so depths 1, 2, and 4 contain zero,
one, and three residual banks.

The [initial benchmark](../reports/unified-deep-lcl.md) exposed differences that
complicated the comparison. Depth 1 lacked a trainable embedding, sparse
initialization extended into bank mixers, and the surrogate probed across
a whole normalized LUT bin. The corrected design trains the embedding at
every depth, keeps sparse initialization at the embedding, and uses ordinary
random mixer initialization in the banks. The surrogate probes one percent
of the current vote mass on either side of a count. The backward pass carries
count sensitivity through the skip connection and accounts for changes in
mass during admission and retirement. The corrections were evaluated together.

After five epochs, the corrected models reached 90.78%, 89.58%, and 91.62%
validation accuracy at depths 1, 2, and 4. Depth 4 also had the lowest train
and validation count CE. Depth 2 trailed depth 1 on both splits. The deepest
configuration learned more published capacity and took longer to train, so
this comparison leaves the effect of depth at matched capacity unresolved.

[Corrected benchmark and learning rule](../reports/step12-f-unified-deep-lcl.md)

## Train longer and constrain bank size

At 100 epochs and a 1M-bit budget per bank, final validation accuracy rose
with depth from 94.68% to 95.56% and 95.84%. Depth 4 peaked earlier, reaching
96.28% at epoch 48. The 100k-bit runs also lowered the readiness threshold
from 1.0 to 0.5. They ended with smaller models and higher count CE at every
depth. The depth-4 run finished at 96.06% validation accuracy with 569,092
logical bits, compared with 95.84% and 763,696 bits at 1M. This comparison
reflects both the budget and threshold changes.

Removing readiness decay at 100k produced small final accuracy changes at
depths 1 and 2. At depth 4 it moved capacity from the classifier into the
residual banks and ended with lower validation accuracy and higher count CE
on the same seed. Similar total size could support different allocations
across the network.

[Long runs, bank activity, and size comparisons](../reports/step12-f-unified-deep-lcl.md#100-epoch-mnist-follow-up)

## Measure what each residual bank changes

The inference probe bypassed each residual bank separately in the saved
depth-4, 100k-bit model and recomputed the downstream stream, readers, and
classifier. Bank 3 contributed a mean 3.74% of the one-votes in the stream
immediately after that bank. Bypassing it changed 8.06% of predictions and
lowered validation accuracy from 96.06% to 90.24%. Bypassing banks 1 and 2
lowered accuracy to 95.76% and 93.90%, respectively. The vote counts measure
how much each bank added locally. The bypasses show the consequence for a
particular trained network, including the later banks' responses. Those
effects can overlap across examples.

[Residual-bank inference probe](../reports/step12-f-unified-deep-lcl.md#residual-bank-inference-probe)

## Step 12.g — Compare a dense Boolean tape

Dense Tape LCL tested another way to pass computation between blocks.
Instead of summing every branch into a shared count stream, it appends
Boolean features that every later stage can read. The original CountQuant
runs supplied downstream wishes to intermediate blocks and developed their
prospective modules. The published intermediate banks stayed empty through
five epochs. Seeding an intermediate module let the restricted classifier
learn from appended features. In the full-tape runs, the same seeding
lowered validation accuracy relative to the unseeded baselines.

Strict BinaryVote with voting-proportion credit grew intermediate banks,
but the resulting features offered little variation across validation
examples. Restoring CountQuant and porting UD-LCL's smoothed credit let
every intermediate bank publish. It lowered count CE at all three depths
relative to exact-credit CountQuant, with higher validation accuracy at
depths 1 and 2 and lower accuracy at depth 4. Together these runs distinguish
three outcomes to track separately: prospective development, publication
of a branch, and changes to classifier behavior.

[Dense Tape LCL experiments](../reports/step12-g-dense-tape-lcl.md)
