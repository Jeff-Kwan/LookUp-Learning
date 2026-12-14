# Integer Count LookUp method

Integer Count LookUp (ICL) maps a binary input to integer class scores. Its
three primitives are Unary–Count (UC), CountQuant LUT (CQLUT), and ZoomNorm
(ZN). The forward pass uses integer counts and Boolean table reads. Training
propagates floating-point utility and uses signed evidence to flip Boolean
parameters at deterministic thresholds.

This document specifies the active [ICL implementation](../icl/README.md).
The [Step 14.1 report](reports/step14-1-direct-bit-learning.md) records the
experiments that led to direct bit learning.

## 1. Architecture and state

Let $n$ be the input dimension, $d$ the residual stream width, $h$ the
intermediate width, $L$ the number of residual blocks, and $C$ the number of
classes. The model stores two bits per UC connection and $K=16$ bits per
CQLUT. Each bit has one signed readiness accumulator during training.

The embedding is a trainable UC from $n$ binary inputs to $d$ counts. Each
residual block contains two CQLUT–UC stages. The first maps the normalized
width-$d$ stream to $h$ counts. The second maps those counts back to $d$, and
its output is added to the original stream. The head reads the normalized
final stream with a CQLUT–UC stage that emits $C$ class scores.

All CQLUTs begin at the midpoint, $T_{j,k}=\mathbf{1}[k\ge K/2]$, and all
their entries can learn. By default the embedding initializes each connection
as constant zero or constant one with probability $0.45$ each, and as identity
or negation with probability $0.05$ each. This gives 10% input-dependent
connections. Other UCs initialize their two bits independently with
probability $1/2$ of being one. The runner can select ordinary embedding or
sparse non-embedding initialization. Readiness begins at zero.

## 2. Forward pass

### Unary–Count

For binary inputs $v_i$, UC stores $U_{ji}(0)$ and $U_{ji}(1)$ for each
connection to output $j$. The output is a count of one-votes.

$$
s_j=\sum_i U_{ji}(v_i)
    = b_j+\sum_i W_{ji}v_i,\qquad
W_{ji}=U_{ji}(1)-U_{ji}(0),\qquad b_j=\sum_i U_{ji}(0).
$$

$W$ has values in $\{-1,0,1\}$ and is derived from the Boolean parameters.
A UC with fan-in $m$ emits counts in $[0,m]$ and has attainable mass $m$.
Batched affine execution computes the same integer result as packed
execution. In the packed form, an input-dependent connection contributes
$v_i\oplus U_{ji}(0)$, and a constant-one connection contributes one.
Population counts sum the selected votes.

### ZoomNorm

For one example, let $S$ be a vector of counts with shared attainable mass.
Define $\ell=\min_j S_j$ and $u=\max_j S_j$. ZoomNorm removes common one- and
zero-votes and adds one pseudovote on each side.

$$
z_j=S_j-\ell+1,\qquad M_Z=u-\ell+2,\qquad
M_Z-z_j=u-S_j+1.
$$

The normalized mass is per example. These formulas give
$1\le z_j<M_Z$ and send any uniform vector to $z_j=1, M_Z=2$.

### CountQuant LUT

A CQLUT maps count $s_j$ and positive mass $M$ to a single Boolean output
using its own row of table bits.

$$
A(v)=\operatorname{clip}(\lfloor Kv\rfloor,0,K-1),\qquad
a_j=A(s_j/M),\qquad v_j=T_{j,a_j}.
$$

The forward address uses integer division of $Ks_j$ by $M$. A count equal
to $M$ selects entry $K-1$. Midpoint initialization emits one precisely
when $2s_j\ge M$, including a tie at half mass. A table can develop any
Boolean pattern over its addresses as its bits change.

### Residual composition and classifier

Write $E$ for the embedding UC, $U_{\ell,1},U_{\ell,2}$ for the two UCs
in block $\ell$, $T_{\ell,1},T_{\ell,2}$ for their CQLUTs, and $U_o,T_o$
for the head. In these equations $T(s,M)$ denotes a CQLUT read and
$\operatorname{ZN}$ returns both counts and mass.

$$
\begin{aligned}
S^0 &= E(x),\\
(z^\ell,M_Z^\ell) &= \operatorname{ZN}(S^{\ell-1}),\\
v^\ell_1 &= T_{\ell,1}(z^\ell,M_Z^\ell),\\
s^\ell_1 &= U_{\ell,1}(v^\ell_1),\\
v^\ell_2 &= T_{\ell,2}(s^\ell_1,d),\\
S^\ell &= S^{\ell-1}+U_{\ell,2}(v^\ell_2)
\qquad (\ell=1,\ldots,L),\\
(z^o,M_Z^o) &= \operatorname{ZN}(S^L),\\
v^o &= T_o(z^o,M_Z^o),\\
o &= U_o(v^o).
\end{aligned}
$$

The attainable residual mass is $n+\ell h$ after block $\ell$. The second
CQLUT in each block uses the fixed mass $d$ of the first UC. With $L=0$ the
embedding feeds the head through ZoomNorm. The classifier predicts
$\arg\max_c o_c$, with the first class index selected on ties.

## 3. Objective and terminal credit

For class counts $o_c$ and target distribution $t_c$, with a hard label
represented by a one-hot target, define the smoothed count probabilities
and count cross-entropy by

$$
a_c=o_c+1,\qquad A_o=\sum_c a_c=C+\sum_c o_c,\qquad
p_c=\frac{a_c}{A_o},\qquad
\mathcal L(o,t)=-\sum_c t_c\log p_c.
$$

The minibatch objective is the mean of this loss. The bit optimizer
aggregates credit per visited parameter address as described in §5.
Utility is signed so that positive gain means lower loss. For an isolated
change $\Delta$ to the class counts in the frozen forward state, the exact
utility gain is

$$
\begin{aligned}
\Gamma_o(\Delta)
&=\mathcal L(o,t)-\mathcal L(o+\Delta,t)\\
&=\sum_c t_c\log\left(1+\frac{\Delta_c}{a_c}\right)
  -\log\left(1+\frac{\sum_c\Delta_c}{A_o}\right).
\end{aligned}
$$

For a visited head UC bit $u=U_{cj}(v^o_j)$, the change is one vote in
class $c$ with sign $\delta=1-2u$. Its per-example flip evidence is

$$
e=t_c\log(1+\delta/a_c)-\log(1+\delta/A_o).
$$

Head CQLUT credit accounts for all class votes influenced by its output
bit. Let $w_{cj}=U_{cj}(1)-U_{cj}(0)$ for the head UC, and remove the
current contribution of binary state $v^o_j$ relative to state zero.
The resulting class counts are $o^{(0,j)}_c=o_c-v^o_j w_{cj}$.
Set $a_c^0=o^{(0,j)}_c+1$, $A^0=\sum_c a_c^0$, and
$k_j=\sum_c w_{cj}$. The utility of setting this head feature to one
relative to zero is

$$
q^o_j
=\sum_c t_c\log\left(
    \frac{A^0(a_c^0+w_{cj})}{(A^0+k_j)a_c^0}
  \right).
$$

With hard targets only the correct-class term contributes. The currently
addressed head CQLUT bit has flip evidence $(1-2v^o_j)q^o_j$. Unaddressed
bits receive no per-example evidence. Terminal UC and CQLUT evidence are
computed from these exact interventions using stable count ratios and
frozen votes.

For propagation through the head CQLUT surrogate, the implementation
uses the same feature utility with an FP32 ratio and logarithm. It
evaluates each logarithm as

$$
\operatorname{log1p}\left(
  \frac{A^0 w_{cj}-a_c^0 k_j}{a_c^0(A^0+k_j)}
\right).
$$

The exact-ratio path is used for the head table's addressed flip evidence,
and the FP32 path supplies the upstream behavioral wish. Terminal
calculation groups or tiles reductions over class and feature dimensions
using the shared forward counts.

## 4. Backward pass through the network

Use $G$ for utility per unit of count and $q$ for a binary behavioral
wish, the utility of state one relative to state zero. UC applies its
affine coefficients to count utility. CQLUT uses the wish both for a
visited-table-bit intervention and for a surrogate sensitivity to the
input count and mass.

### Nonterminal Unary–Count

Given downstream count utility $G_j$, the input wish and flip evidence
for connection entry $(j,i,a)$ are

$$
q_i=\sum_j W_{ji}G_j,\qquad
e_{ji,a}=\mathbf{1}[v_i=a](1-2U_{ji}(a))G_j.
$$

A change to an addressed UC bit changes one output count by one unit
under the local utility model. The affine transpose carries the effect
of changing a binary input across every UC output it drives.

### CQLUT

If the frozen address in a table row is $a_j$, then the local flip evidence
for its entry $k$ is

$$
e_{j,k}=\mathbf{1}[a_j=k](1-2T_{j,k})q_j.
$$

At a nonterminal stage, $q_j$ comes from the following UC. At the head,
the exact count-loss feature wish supplies table-bit evidence as in §3.

For upstream credit, define a centered probe radius
$\varepsilon=1/64$ in normalized count coordinates. The probe locations
in raw count coordinates are $s_j\pm\varepsilon M$, with fractional
positions carried through quantization. Using the clipped address
function $A$ from §2 gives

$$
\begin{aligned}
D_j &=
\frac{
 T_{j,A(s_j/M+\varepsilon)}-T_{j,A(s_j/M-\varepsilon)}
}{2\varepsilon M},\\
G_{s_j} &= q_j D_j,\\
G_M &=-\frac{1}{M}\sum_j s_j G_{s_j}.
\end{aligned}
$$

The mass utility follows from changing the common denominator in
$s_j/M$. The fixed-mass CQLUT in the second stage of a residual block
returns count utility only. The surrogate supplies credit where the probe
reads differ, preserving the sign of rising and falling transitions.

### ZoomNorm

Let $\alpha_j$ and $\beta_j$ split credit uniformly among the coordinates
tied for the minimum and maximum of $S$, respectively.

$$
\alpha_j=\frac{\mathbf{1}[S_j=\ell]}{\sum_i\mathbf{1}[S_i=\ell]},
\qquad
\beta_j=\frac{\mathbf{1}[S_j=u]}{\sum_i\mathbf{1}[S_i=u]}.
$$

Given utility $G_{z_j}$ for the normalized counts and $G_{M_Z}$ for
their mass, the utility of the original counts is

$$
G_{S_j}=G_{z_j}
        -\alpha_j\left(\sum_i G_{z_i}+G_{M_Z}\right)
        +\beta_jG_{M_Z}.
$$

The original attainable mass has zero utility because it cancels from
the forward operation. On uniform rows the formula becomes
$G_{S_j}=G_{z_j}-\operatorname{mean}_iG_{z_i}$. The output utility sums to
zero across coordinates in exact arithmetic, matching forward translation
invariance.

### Reverse traversal of residual blocks

The head feature wish propagates through the head CQLUT and ZoomNorm to
give $G_{S^L}$. For a block receiving utility $G_{S^\ell}$, the residual
addition sends the same utility along the identity and residual branches.
The residual path traverses UC 2, CQLUT 2, UC 1, CQLUT 1, and ZoomNorm
in that order. Each trainable layer collects its addressed evidence on
the way. If this path returns $G_{\mathrm{branch}}$ at the block input,
then

$$
G_{S^{\ell-1}}=G_{S^\ell}+G_{\mathrm{branch}}.
$$

Repeat from block $L$ back to block $1$. The resulting $G_{S^0}$ gives the
embedding's UC evidence, with the observed binary input selecting the
address on each connection.

## 5. Addressed evidence and direct bit optimization

For each parameter bit $p$, let $\mathcal V_p$ be the examples that
visited its address, and let $e_{bp}$ be the signed flip evidence for
example $b$. Aggregate the visit count and the first and second moments.

$$
n_p=|\mathcal V_p|,\qquad
m_p=\sum_{b\in \mathcal V_p}e_{bp},\qquad
v_p=\sum_{b\in \mathcal V_p}e_{bp}^2.
$$

The minibatch evidence is the mean of the visited evidence divided by
its RMS.

$$
E_p=
\begin{cases}
\dfrac{m_p}{\sqrt{n_p v_p}}, & n_p v_p>0,\\
0,& n_p v_p=0.
\end{cases}
$$

A visited example with zero utility still contributes to $n_p$.
Unvisited examples are excluded. By Cauchy–Schwarz, $E_p\in[-1,1]$ in
exact arithmetic. For a bit whose frozen value is $\theta_p$, a reduction
can accumulate utility oriented from zero to one and multiply the first
moment by $1-2\theta_p$ afterward. The squared moment is invariant to
that sign.

For nonterminal UC, let $X$ and $G$ hold the binary inputs and count
utilities with one row per example. The address one moments before
applying the bit sign are $G^\top X$ and $(G\odot G)^\top X$. The address
zero moments use the corresponding contractions with $1-X$, which can
also be obtained by subtracting the address one contractions from the
total. CQLUT moments are grouped by the frozen addresses. The
implementation uses FP32 moments in power-of-two units to control
numerical range and recovers small complements by direct reduction where
subtraction would be inaccurate.

At global minibatch update $t$, each bit $\theta_{p,t}$ has one signed
readiness value $r_{p,t}$. With retention $\rho$ and positive threshold
$\kappa_t$, compute

$$
\begin{aligned}
\widehat r_{p,t}&=\rho r_{p,t}+E_{p,t},\\
f_{p,t}&=\mathbf{1}[\widehat r_{p,t}\ge\kappa_t],\\
\theta_{p,t+1}&=\theta_{p,t}\oplus f_{p,t},\\
r_{p,t+1}&=
\begin{cases}
0,& f_{p,t}=1,\\
\widehat r_{p,t},&f_{p,t}=0.
\end{cases}
\end{aligned}
$$

Readiness can be negative. Retention applies every minibatch, including
batches that never address the bit. A flip changes the bit once and
resets its accumulator. The default learner uses $\rho=0.99$, and the
MNIST runner defaults to constant $\kappa_t=1$. For a linear schedule of
$T>1$ planned updates, with $t$ indexed from zero, the runner uses

$$
\kappa_t=\kappa_{\mathrm{start}}+
  (\kappa_{\mathrm{end}}-\kappa_{\mathrm{start}})
  \operatorname{clip}\left(\frac{t}{T-1},0,1\right).
$$

A one-update schedule uses the starting threshold. The trainable parameter
state is Boolean. Readiness tracks evidence for changing the current
state, and all dimensions and parameter addresses persist throughout
training.

## 6. Complete minibatch algorithm

1. Freeze the current UC and CQLUT bits. Run the integer forward pass and
   retain the binary features, CQLUT addresses, counts, and normalized
   masses.
2. Compute exact terminal flip evidence and the head feature wishes from
   count cross-entropy in the frozen state.
3. Carry upstream utility through the head and residual blocks. Accumulate
   the addressed UC and CQLUT evidence, including the embedding.
4. Reduce visited evidence to one RMS-normalized value per bit. Update all
   readiness accumulators, determine the flip masks, and publish the new
   bit arrays together.
5. Start the next minibatch from the new executable. Inference uses the
   same forward computation with the saved Boolean parameters.

All proposed flips are scored against the same frozen network. Simultaneous
flips can interact, so a positive local score can coexist with a higher
loss after publication.
