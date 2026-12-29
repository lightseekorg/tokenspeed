# Short causal convolutions

`inkling_ring_sconv` uses the same raw-input ring and checkpoint fields for
static and dynamic weights. Prefill reads pre-chunk values from the input
checkpoint, while decode and verification read them from the ring. The output
multiplier never changes stored raw inputs.

Callers explicitly supply `dynamic_weights` and `output_scale`. Static callers
pass `None` and their selected scale. Legacy unscaled callers pass `1.0`.
Dynamic coefficients have shape `[tokens, heads, width]`, where `heads` divides
the channel count. Each coefficient applies to all channels in one head.

Weights retain shape `[channels, width]` and can use explicit strides. Static
taps run from oldest to current. Dynamic taps instead use causal lag: tap zero
is current, followed by earlier positions. A dynamic coefficient rounds to the
input dtype as it loads, then adds to the static coefficient in FP32 before
multiplication. A native `[width, channels]` dynamic static-weight tensor can
pass as its transpose view.

Static accumulation starts at zero and uses FP32 fused multiply-add for every
tap. Dynamic accumulation uses a multiply for tap zero and fused multiply-add
for subsequent taps. The kernel then adds the optional current-input residual
and applies `output_scale` before the output store. The source and destination
dtypes determine materialization. These operations preserve the supplied
reference's accumulation order.

A `[tokens, slots, channels]` input represents MoE route rows. Every load sums
the slots in FP32 slot order from `+0.0` and rounds once. That sum is the input
everywhere, including the ring and checkpoints. `inkling_ring_sconv_mailbox`
reads its slots from a Lamport mailbox (`ops.communication.mailbox`). Each
rank's producer publishes its partials, and the decode kernel polls each slot
until it holds no armed `-0.0`, sums the slots in rank order, and re-arms them.
One program covers every token for its channels, making it the slots' only
reader. It waits on its PDL predecessor only before its stores.

Prefill restoration addresses raw checkpoint rows by causal lag. Prefill
launches one extra program row per request beside the token tiles. Only those
edge programs touch the checkpoint: they compute a warm request's first
`W - 1` rows, restore its window into the ring, and publish. The token tiles
compute every other row from the chunk alone, which keeps them lean.

With a `token_range`, prefill runs the tiles of that range plus, per request,
the tiles around its last `R` rows that the range doesn't hold. A
sequence-parallel rank then computes its share of the output rows and still
writes every request's ring and published window. It reads only its rows, the
`W - 1` rows before them, and each request's last `R` rows. Changing
coefficient order doesn't change those rows' physical order. Padded request
slots never write ring or checkpoint state. The runtime helper selects the
K, V, or adjacent K+V checkpoint fields. Unsupported channel spans
raise an error.

Under PDL, the `inkling_ring_sconv` decode kernel triggers its dependents
before its own wait. It loads its request metadata and pre-chunk ring taps
before that wait. It follows projections and collectives, which all wait first.

In GDN chain verification, scratch row `i * (verify_width + 1)` holds the
committed convolution window for request `i`. The first recurrent layer seeds
all layers and waits before reading its window. Each subsequent scratch-backed
convolution can load its seeded window and static weights while the preceding
input projection runs. Projected inputs and replay gates are read after the
PDL wait. Per-token output windows and replay payloads keep their usual layout.
Tree verification and retained-ring convolution use their own history mapping.

## Prefill convolution for Q, K, and V outputs

`causal_conv1d_qkv_fn` is `causal_conv1d_fn` for a packed `[q | k | v]` channel
layout. It writes output to contiguous `[tokens, key_dim]`,
`[tokens, key_dim]`, and `[tokens, value_dim]` rows instead of packed rows. The
values match those produced by the packed output followed by the GDN Q/K/V
split pass, bit for bit. The convolution state update is also the same.

Both widths must be multiples of `PREFILL_QKV_CHANNEL_MULTIPLE`. On NVIDIA
Hopper and later, the CuTe DSL kernel uses the same tile and arithmetic as the
packed CuTe DSL kernel. Each thread stores its four channels to the Q, K, or V
row that holds them. Other GPUs use the Triton kernel.

GDN, KDA, and Mamba2 prefill use this fused kernel instead of the convolution
and split pass on every platform except Hopper. On Hopper, the split also zeroes
rows past the live tokens. Backends whose scan reads strided Q/K/V views, such
as KDA with `cutedsl_kda` or cuDNN, keep those views.

With `l2norm_head_dim=128`, the CuTe DSL kernel also L2-normalizes every Q and
K head on output, bit for bit as `l2norm_fwd` would. A 128-channel head is one
warp, and each lane pair represents one thread of `l2norm_fwd`: the same FP32
sum order (its eight channels, then a 16-lane butterfly), epsilon `1e-6`,
`sqrt.approx.ftz`, and division. Only that kernel's trait admits the option.
`causal_conv1d_qkv_l2norm_supported` tells a caller whether it applies, and GDN
prefill then skips the scan's own Q/K L2 norm.
