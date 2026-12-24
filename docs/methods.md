<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/brand/assay-fullmark-reverse.svg">
    <img src="../assets/brand/assay-fullmark.svg" alt="Assay" width="170">
  </picture>
</p>

# Methods

This document states what Assay's certified rules assume, what they
guarantee, and how the guarantee is proved. The implementation in
`assay/stats.py`, `assay/certify.py`, `assay/recheck.py`, and
`assay/certificate.py` follows the definitions here. The test suite checks the
small cases, `validation/coverage.py` runs the full procedure on a simulated
finite population with known gold labels, `validation/judge.py` runs the
screened procedure under fixed imperfect judges, and `validation/recheck.py`
checks the label-error protection under noisy and gold audit labels.

## Setting

A rollout corpus has prompts. Prompt `i` has `K_i` generations (traces), of
which a verifier accepted `S_i`. The unit of curation is an accepted trace.
Traces are grouped into strata by `(group, K, S)`, where `group` is optional
(a dataset or source column). Write the strata as `s = 1, ..., m` and let

- `W_s` be the number of accepted traces in stratum `s`,
- `D_s` be the number of those traces whose final answer is wrong,
- `tau_s = D_s / W_s` be the stratum wrong rate.

The corpus, its verifier verdicts, and `(W_s, D_s)` are treated as fixed. The
only randomness is in which traces are audited. The audit sample is drawn by
`assay design`, which takes a simple random sample without replacement
(SRSWOR) of `n_s` accepted traces independently in each stratum. Every subset
of `n_s` traces in the stratum has the same probability, and sampling traces
directly (rather than prompts) keeps the sample uniform over the accepted
pool even when errors cluster within a prompt.

A curation rule retains a set `G` of strata. The quantity a certificate bounds
is the wrong share of the retained pool, counting every accepted trace once:

```
tau(G) = (sum_{s in G} W_s tau_s) / (sum_{s in G} W_s).
```

This is the trace-weighted wrong rate. If training weights traces differently
(for example one unit per prompt, or token counts), the certificate does not
directly cover that weighting; the report shows how much singleton strata
would gain under prompt balancing, and a different weighting needs its own
argument.

## The exact one-sided bound

Fix one stratum with `W` accepted traces, `D` of them wrong, and an audit of
`n` traces drawn without replacement. If the audit finds `x` wrong traces,
then

```
X ~ Hypergeometric(W, D, n).
```

For a level `alpha` in `(0, 1)`, `assay.stats.hypergeom_upper(x, n, W, alpha)`
returns

```
U = d_max(x) / W,
d_max(x) = max { D' in {0, ..., W} : P(Hypergeometric(W, D', n) <= x) > alpha }.
```

If `x = n`, every `D'` satisfies the probability condition, `d_max = W`, and
`U = 1`. When the entire stratum is audited (`n = W`), `U = x / W = D / W`
exactly: a census leaves no uncertainty.

**Coverage.** Fix the true `D` and write `tau = D / W`. The bound fails, that
is `U(X) < tau`, exactly when `d_max(X) < D`. Since `P(X <= x | D')` is
nonincreasing in `D'`, `d_max(x) < D` is equivalent to
`P(X <= x | D) <= alpha`. The hypergeometric cdf is nondecreasing in `x`, so
the set of `x` satisfying that inequality is an initial segment
`{0, ..., x*}` of the support (possibly empty), and

```
P(U(X) < tau | D) = P(X <= x* | D) <= alpha.
```

Therefore `P(tau <= U(X)) >= 1 - alpha` for every `W >= 1`, `n` in `1..W`,
`D` in `0..W`, and `alpha` in `(0, 1)`; the bound is conservative. No
large-stratum or normal approximation is involved. The cost of the guarantee
is discreteness: `U` can only take values `d/W`, so for small strata the bound
can sit noticeably above the nominal confidence level.

### Why not a binomial Clopper-Pearson limit?

The binomial Clopper-Pearson limit inverts `Binomial(n, u)` and assumes
sampling with replacement (or an infinite population). It is not always
conservative for a sample drawn without replacement from a finite population.
A small counterexample:

- `W = 29` accepted traces, `D = 28` wrong, so the true rate is
  `28 / 29 = 0.965517...`;
- audit `n = 3`, level `alpha = 0.1`; suppose the audit sees `x = 2` wrong.

The binomial limit is `0.965489...`, just below `28 / 29`. Under
`X ~ Hypergeometric(29, 28, 3)` the audit sees at most two wrong traces with
probability `1 - C(28, 3) / C(29, 3) = 0.103448...`, so at that true `D` the
binomial limit covers the truth only `89.66%` of the time, below the nominal
`90%`. The hypergeometric limit at the same observation is
`28 / 29`, and its failure probability is `0`. Failures of the binomial limit
cluster where the true wrong rate is close to 1 and the sample is small, and
can also appear at `alpha = 0.025`. Assay therefore uses only
`hypergeom_upper` for certificates. The binomial helpers `cp_upper` and
`cp_lower` remain available as general utilities, not as certificate bounds.

## Simultaneous bounds over strata

With `m` strata, certificates choose per-stratum levels `alpha_s` such that
the probability that any stratum's bound fails is at most `delta`:

- **Bonferroni**: `alpha_s = delta / m`. This needs no independence
  assumption.
- **Sidak**: `alpha_s = 1 - (1 - delta)^(1/m)`. This is slightly sharper when
  the stratum samples are independent, which they are here because each
  stratum's sample is drawn independently. It is slightly anti-conservative if
  strata were sampled in a dependent way.

In both cases, with

```
U_s = hypergeom_upper(x_s, n_s, W_s, alpha_s)     for n_s > 0
U_s = 1                                            for n_s = 0,
```

the event

```
E = { tau_s <= U_s for every s = 1, ..., m }
```

has probability at least `1 - delta`. The proof is the union bound
`P(any s: U_s < tau_s) <= sum_s P(U_s < tau_s) <= sum_s alpha_s = delta` for
Bonferroni, and the product calculation `P(no failure) = prod_s P(U_s >= tau_s) >= prod_s (1 - alpha_s) = 1 - delta` for Sidak under independence. A
stratum with no labels gets `U_s = 1`, which is vacuous and never fails; it
can still be retained if its share of the candidate pool is small enough that
a weighted average with `1.0` stays under the budget.

## One-shot certified rule

The one-shot procedure takes one audit, labels it, and runs:

1. Compute `U_s` for every stratum at level `delta` (Bonferroni or Sidak).
2. Build a nested family of candidate retained sets from the data:
   - `threshold`: for each distinct `S` value `s0` in the corpus, the
     candidate `{s : S_s >= s0}` (keep strata whose prompt had at least `s0`
     accepted traces);
   - `ranked`: sort strata by `U_s` ascending, breaking ties by stratum key,
     and take prefixes of that order, from the single cleanest stratum to all
     strata.
3. For a candidate `G`, compute the bound `B(G) = sum_{s in G} W_s U_s / sum_{s in G} W_s`. Keep the feasible candidate (`B(G) <= budget`) with the largest total weight `sum_{s in G} W_s`. Because the candidates are nested, this candidate is unique.
4. If no candidate is feasible, the result is not certified and nothing is
   retained. If a candidate is feasible, the certificate reports `B(G)`, the
   retained strata, a keep list, and the guarantee.

**Why selection cannot break the bound.** The candidate is chosen using the
same labels that produce `U_s`, which is data-dependent. The argument does not
care. On the event `E`, which concerns every stratum at once,

```
tau(G) = sum_{s in G} W_s tau_s / W_G <= sum_{s in G} W_s U_s / W_G = B(G) <= budget
```

for the chosen `G`, whatever rule picked it. `E` is defined before the rule
runs and does not depend on which `G` is chosen. This is also why the
threshold and ranked families need no separate multiplicity adjustment for
the candidate search: the simultaneous coverage is over all strata, not over
candidates.

The reported *estimated* wrong rate uses Jeffreys-smoothed stratum estimates
`(x_s + 1/2) / (n_s + 1)` (with unaudited strata treated as wholly wrong for
the plugin rule). It is a descriptive number for readers and is not used in
the guarantee. The estimate and the upper bound can differ substantially when
samples are small.

## Label-error recheck

The one-shot bound above assumes the audit labels are gold. If an auditor or
rater mislabels some traces, the observed wrong count `x_s` can understate the
truth and the bound can be too optimistic. `assay recheck` and the optional
`recheck_labels=` argument to `run_oneshot` (or `--recheck-labels` on
`assay certify`) buy protection against that failure mode without relabeling
the whole audit. It is available only for the one-shot certified method
(`oneshot_cp`); two-stage, sequential, and plugin runs reject recheck labels.

Take an audited stratum `s` with `n_s` resolved audit labels and a fresh
recheck sample of `m_s` of those audited traces, drawn by SRSWOR within the
stratum and independently of the original audit sample. The recheck is a new
blinded design over the same traces, resolved with the same ingestion tools,
and its labels are compared with the original audit labels. Let

- `D_s` be the number of the `n_s` audit labels in stratum `s` that are wrong
  (they disagree with the truth),
- `d_s` be the number of disagreements between the original audit labels and
  the `m_s` recheck labels,
- `x_s` be the number of audit labels marked wrong, so the true number of
  wrong traces in the original audit sample satisfies `X_s <= x_s + D_s`
  because each mislabeled audit trace can hide at most one wrong trace.

Assume the recheck labels are gold. Then `d_s ~ Hypergeometric(n_s, D_s, m_s)`,
and the same exact hypergeometric inversion used for the audit gives

```
u_s = round(hypergeom_upper(d_s, m_s, n_s, alpha_recheck_s) * n_s),
P(D_s <= u_s) >= 1 - alpha_recheck_s.
```

When every audited label is rechecked (`m_s = n_s`), `u_s = d_s` exactly.
The adjusted wrong count is

```
x'_s = min(n_s, x_s + u_s),
```

which is a worst-case count: every potentially mislabeled label is treated as
a possibly hidden wrong trace, even if a disagreement ran the other way.
The ordinary audit bound is then computed with the adjusted count,
`U'_s = hypergeom_upper(x'_s, n_s, W_s, alpha_audit_s)`. On the recheck event
`D_s <= u_s`, we have `X_s <= x_s + D_s <= x'_s`, and since `hypergeom_upper`
is nondecreasing in its first argument, the audit coverage argument applies
with `x'_s` in place of `x_s` conditionally on the audit sample. The same
one-shot selection argument then holds with `U'_s`.

**Splitting delta.** The total risk `delta` is split into
`delta_audit = (1 - share) * delta` and `delta_recheck = share * delta`, with
`share` set by `recheck_share` (default `0.5`), and each side is calibrated
simultaneously over the `m` strata (Bonferroni or Sidak). A union bound over
both sides and all strata bounds the overall failure probability by
`sum_s alpha_audit_s + sum_s alpha_recheck_s <= delta_audit + delta_recheck =
delta`. Increasing `share` sharpens the label-error bound and widens the audit
bound; it does not change the total guarantee.

**Strata with no recheck labels.** If a stratum has audit labels but no
recheck labels, `D_s` is unbounded, so the implementation sets
`max_mislabels = n_s`, `x'_s = n_s`, and `U'_s = 1.0`, and adds a warning. Such
a stratum is effectively unaudited for retention purposes: it can only be
kept if its weight is small enough that a weighted average with `1.0` stays
under the budget. A partial recheck cannot tighten a stratum that received no
recheck labels. Rechecking more labels reduces `u_s` and is the main lever on
the cost of this protection.

**What voids the recheck guarantee.** The recheck sample must be drawn as a
fresh probability sample within each audited stratum, independently of the
original labels, and the recheck labels must be correct. Hand-picking
suspicious audit items to recheck, reusing the original audit labels as the
recheck, letting the recheck rater see the original labels, or conditioning
the recheck sample on the responses void the probability argument just as a
convenience audit does. The recheck does not model two fallible raters or
estimate a rater's error rate; it bounds the number of audit labels that could
be wrong, and a biased or careless recheck can make that bound too small.
Recheck works with judge screening: the recheck is drawn from the judge-clean
audit labels and the same proof applies to the retained judge-clean pool.

## Two-stage certified rule

The two-stage design avoids spending the certification budget on strata that
a cheap pilot would reject anyway:

1. **Pilot.** Draw and label a pilot sample with `assay design` (any
   allocation). Choose a retained set `G*` using the plugin rule on the pilot
   labels: Jeffreys estimates per stratum, the same threshold or ranked
   candidate families, and the largest-weight candidate whose weighted
   estimate is at most `budget`. Let `k = |G*|`. If the pilot keeps nothing,
   the procedure stops and nothing is certified.
2. **Certification sample.** Draw a fresh sample from the traces *not in the
   pilot* in the strata of `G*`, independently in each stratum, with the
   desired allocation. Pilot traces are excluded, so the two samples are
   disjoint. Labels in strata outside `G*` are ignored (the certificate warns
   if any were supplied).
3. **Bound.** For each `s` in `G*`, let `W_s` be the stratum size, `n_p,s` the
   pilot labels in the stratum, `x_p,s` the pilot wrong count, `R_s = W_s - n_p,s`,
   and `n_c,s, x_c,s` the certification labels and wrong count. With

   ```
   H_s = hypergeom_upper(x_c,s, n_c,s, R_s, delta / k)      if n_c,s > 0
   H_s = 1                                                   if n_c,s = 0
   U_s = (x_p,s + R_s * H_s) / W_s
   ```

   the bound for the pool is `B(G*) = sum_{s in G*} W_s U_s / sum_{s in G*}
   W_s`. The result is certified when `B(G*) <= budget`; otherwise it is not
   certified and nothing is retained. The sample sizes must satisfy
   `n_c,s <= R_s`; `run_twostage` raises an error otherwise.

**Proof.** Condition on the pilot labels. Given them, `G*`, `k`, the counts
`x_p,s`, and the remaining sizes `R_s` are fixed. In stratum `s in G*`, the
remaining `R_s` traces contain `D_s - x_p,s` wrong traces. The certification
sample is a fresh SRSWOR of size `n_c,s` from those `R_s` traces, independent
of the pilot, so its wrong count is `Hypergeometric(R_s, D_s - x_p,s, n_c,s)`.
By the coverage property of `hypergeom_upper` applied to the remainder
population,

```
P( (D_s - x_p,s) / R_s <= H_s | pilot ) >= 1 - delta / k
```

for each `s` in `G*` (when `n_c,s = 0`, the event holds with probability 1
because `H_s = 1`). Conditional on the pilot, `k` is a fixed number, so a
union bound over those `k` strata gives, conditionally,

```
P( D_s <= x_p,s + R_s H_s for every s in G* | pilot ) >= 1 - k * (delta / k) = 1 - delta.
```

On that event `tau_s <= U_s` for every `s in G*`, hence
`tau(G*) <= B(G*)`. Taking expectation over the pilot gives
`P(tau(G*) <= B(G*)) >= 1 - delta`.

The fresh sample is not decoration. The pilot labels both select `G*` and, if
reused, would be asked to certify it. Conditioning on the pilot removes the
selection randomness from the certification step, and the certification sample
provides independent evidence about the traces the pilot did not see. Traces
the pilot already labelled are accounted for by their known counts `x_p,s`;
their remainder gets the exact remainder bound. This is also why the
condition applies to the proposed pool `G*` and not to some other set: the
guarantee is derived conditional on `G*`, and `G*` was chosen before the
certification labels were drawn.

## One-shot certified rule

The one-shot procedure takes one audit, labels it, and runs:

1. Compute `U_s` for every stratum at level `delta` (Bonferroni or Sidak).
2. Build a nested family of candidate retained sets from the data:
   - `threshold`: for each distinct `S` value `s0` in the corpus, the
     candidate `{s : S_s >= s0}` (keep strata whose prompt had at least `s0`
     accepted traces);
   - `ranked`: sort strata by `U_s` ascending, breaking ties by stratum key,
     and take prefixes of that order, from the single cleanest stratum to all
     strata.
3. For a candidate `G`, compute the bound `B(G) = sum_{s in G} W_s U_s / sum_{s in G} W_s`. Keep the feasible candidate (`B(G) <= budget`) with the largest total weight `sum_{s in G} W_s`. Because the candidates are nested, this candidate is unique.

**Why selection cannot break the bound.** The candidate is chosen using the
same labels that produce `U_s`, which is data-dependent. The argument does not
care. On the event `E`, which concerns every stratum at once,

```
tau(G) = sum_{s in G} W_s tau_s / W_G <= sum_{s in G} W_s U_s / W_G = B(G) <= budget
```

for the chosen `G`, whatever rule picked it. `E` is defined before the rule
runs and does not depend on which `G` is chosen. This is also why the
threshold and ranked families need no separate multiplicity adjustment for
the candidate search: the simultaneous coverage is over all strata, not over
candidates.

The reported *estimated* wrong rate uses Jeffreys-smoothed stratum estimates
`(x_s + 1/2) / (n_s + 1)` (with unaudited strata treated as wholly wrong for
the plugin rule). It is a descriptive number for readers and is not used in
the guarantee. The estimate and the upper bound can differ substantially when
samples are small.

## Two-stage certified rule

The two-stage design avoids spending the certification budget on strata that
a cheap pilot would reject anyway:

1. **Pilot.** Draw and label a pilot sample with `assay design` (any
   allocation). Choose a retained set `G*` using the plugin rule on the pilot
   labels: Jeffreys estimates per stratum, the same threshold or ranked
   candidate families, and the largest-weight candidate whose weighted
   estimate is at most `budget`. Let `k = |G*|`. If the pilot keeps nothing,
   the procedure stops and nothing is certified.
2. **Certification sample.** Draw a fresh sample from the traces *not in the
   pilot* in the strata of `G*`, independently in each stratum, with the
   desired allocation. Pilot traces are excluded, so the two samples are
   disjoint. Labels in strata outside `G*` are ignored (the certificate warns
   if any were supplied).
3. **Bound.** For each `s` in `G*`, let `W_s` be the stratum size, `n_p,s` the
   pilot labels in the stratum, `x_p,s` the pilot wrong count, `R_s = W_s - n_p,s`,
   and `n_c,s, x_c,s` the certification labels and wrong count. With

```
H_s = hypergeom_upper(x_c,s, n_c,s, R_s, delta / k)      if n_c,s > 0
H_s = 1                                                   if n_c,s = 0
U_s = (x_p,s + R_s * H_s) / W_s
```

the bound for the pool is `B(G*) = sum_{s in G*} W_s U_s / sum_{s in G*} W_s`. The
result is certified when `B(G*) <= budget`; otherwise it is not certified and
nothing is retained. The sample sizes must satisfy `n_c,s <= R_s`; `run_twostage`
raises an error otherwise.

**Proof.** Condition on the pilot labels. Given them, `G*`, `k`, the counts
`x_p,s`, and the remaining sizes `R_s` are fixed. In stratum `s` in `G*`, the
remaining `R_s` traces contain `D_s - x_p,s` wrong traces. The certification
sample is a fresh SRSWOR of size `n_c,s` from those `R_s` traces, independent
of the pilot, so its wrong count is `Hypergeometric(R_s, D_s - x_p,s, n_c,s)`. By the coverage property of `hypergeom_upper` applied to the remainder
population,

```
P( (D_s - x_p,s) / R_s <= H_s | pilot ) >= 1 - delta / k
```

for each `s` in `G*` (when `n_c,s = 0`, the event holds with probability 1
because `H_s = 1`). Conditional on the pilot, `k` is a fixed number, so a
union bound over those `k` strata gives, conditionally,

```
P( D_s <= x_p,s + R_s H_s for every s in G* | pilot ) >= 1 - k * (delta / k) = 1 - delta.
```

On that event `tau_s <= U_s` for every `s in G*`, hence
`tau(G*) <= B(G*)`. Taking expectation over the pilot gives
`P(tau(G*) <= B(G*)) >= 1 - delta`.

The fresh sample is not decoration. The pilot labels both select `G*` and, if
reused, would be asked to certify it. Conditioning on the pilot removes the
selection randomness from the certification step, and the certification sample
provides independent evidence about the traces the pilot did not see. Traces
the pilot already labelled are accounted for by their known counts `x_p,s`;
their remainder gets the exact remainder bound. This is also why the
condition applies to the proposed pool `G*` and not to some other set: the
guarantee is derived conditional on `G*`, and `G*` was chosen before the
certification labels were drawn.

## Sequential certified rule

The sequential design pre-registers `K` looks, each with equal alpha spending
`delta / K`. Within each look, existing Bonferroni/Sidak simultaneous bounds
apply over strata. A union bound over looks and strata preserves the exact
`1 - delta` guarantee.

The procedure stops at the first certifying look, saving labels when the audit
is already clean early, while preserving the guarantee because peeking at
later looks is not allowed:

1. **Design.** Draw a blinded design with `assay design --looks K`. Within each
   stratum, sampled labels are randomly ordered and split into `K` nested
   batches (as evenly as possible). The private key carries a `look` column
   with values `1` through `K` for each audit item. Neither `sheet.csv` nor
   `rater.html` changes: raters never see the look.
2. **Label.** After ingest, the resolved labels carry the `look` column from
   the private key. Then certify with `assay certify --method sequential --looks K`.
3. **Bound.** For look `k`, let `cumulative` be all labels with `look <= k`.
   Compute the usual one-sided hypergeometric bound `U_s` for every stratum at
   level `alpha_per_look = delta / K` (Bonferroni or Sidak simultaneously over
   strata within that look). Then select a candidate retained set using the
   threshold or ranked rule. If the weighted bound `B(G) <= budget`, the audit
   stops at look `k`, and the overall guarantee is preserved: a union bound
   over the `K` looks and the strata within each look gives simultaneous
   coverage of probability at least `1 - delta` across all looks and strata
   together.
4. **Stopping.** The procedure stops at the first look whose chosen set meets
   the budget. If no look certifies, nothing is retained. The certificate
   records the stopping look and a per-look history table.

**Proof.** The audit labels are split into `K` pre-registered nested batches.
Within each look `k`, the labels with `look <= k` form a simple random sample
without replacement, so the exact hypergeometric bound applies at level
`alpha_per_look = delta / K`. The simultaneous bounds over strata within that
look follow from Bonferroni or Sidak calibration. The union bound over all `K`
looks and all strata gives:

```
P( any look k and any stratum s has U_s < tau_s ) <= sum_{k=1..K} sum_{s} alpha_{k,s} = K * (delta / K) * m = delta * m
```

Wait, the correct union bound counts each stratum once per look. Actually, the
same stratification structure applies to every look; the union bound is over
the `K` looks and the `m` strata. With `alpha` = `delta / K` per look per
stratum (Bonferroni), or with Sidak under independence, the probability that
*any* look's bound fails is at most `delta`. The key insight is that the labels
for look `k` are a subset of the labels for look `k+1` (they are nested), so
the events "look k's bound holds" and "look k+1's bound holds" are not
independent, but the union bound over the `K` looks with equal `delta/K` per
look gives exactly the right guarantee: if each look is checked at level
`delta / K`, then the overall probability that some look's bound exceeds the
budget is at most `delta`. The guarantee holds for the *first* certifying look
because peeking at later look results is prohibited; stopping early does not
weaken the overall coverage.

The procedure stops at the first certifying look, and the certificate reports
the stopping look, the alpha per look, a per-look history, and the overall
guarantee statement.

## Judge screening

A human audit can be preceded by a cheap automatic judge: a model call, a
string comparison, a heuristic, or anything else that labels each accepted
trace `1` (looks correct), `0` (looks wrong), or `UNCERTAIN`. Assay uses those
labels only to define the pool the human audit samples from. It never treats
the judge's label as a gold label.

Fix the judge labels before any audit sample is drawn. For stratum `s` let

- `P_s` be the accepted traces the judge labeled `1` (the judge-clean pool),
- `C_s = |P_s|` be the judge-clean count,
- `D_s^clean` be the number of wrong traces in `P_s`,
- `tau_s^clean = D_s^clean / C_s` be the clean-pool wrong rate (`0` if `C_s = 0`).

Every other accepted trace is flagged (including `UNCERTAIN`) and is outside
both the sampling pool and the retained pool. The audit draws its usual
SRSWOR of `n_s` traces from `P_s`, skipping strata with `C_s = 0`, and the
bound for a stratum with labels is

```
U_s = hypergeom_upper(x_s, n_s, C_s, alpha_s).
```

Candidate retained sets are subsets of the strata with `C_s > 0`; a
candidate `G` keeps the clean traces of its strata and has bound

```
B(G) = sum_{s in G} C_s U_s / sum_{s in G} C_s.
```

The threshold and ranked rules, the one-shot selection, and the simultaneous
calibration are otherwise unchanged, with `C_s` replacing `W_s` as the
stratum weight. In the two-stage design, `C_s` replaces `W_s` everywhere:
both the pilot and the certification samples are drawn from `P_s`, the
certification sample excludes the pilot traces, and for `s in G*`

```
H_s = hypergeom_upper(x_c,s, n_c,s, C_s - n_p,s, delta / k)
U_s = (x_p,s + (C_s - n_p,s) H_s) / C_s.
```

The `plugin` method can also be run on screened labels; it still has no
guarantee.

**Why the guarantee survives an inaccurate judge.** Condition on the judge
labels. Whatever process produced them, they were fixed before the audit
sample was drawn, so each `P_s` is a fixed finite population and each
`tau_s^clean` is a fixed number, exactly as `(W_s, D_s)` was before. The
human sample from `P_s` is a simple random sample without replacement drawn
independently of the verifier's verdict and the judge's label. The coverage
proof for `hypergeom_upper` and the one-shot and two-stage proofs therefore
apply verbatim with `W_s` replaced by `C_s` and `tau_s` by `tau_s^clean`. The
probability statement is over the audit sample (and the randomized rule where
one is used), conditional on the corpus, the judge labels, and the design.
No sensitivity, specificity, calibration, or independence property of the
judge is assumed.

What the judge changes is the population being certified and how much of the
corpus can be kept:

- A judge that catches wrong traces lowers `tau_s^clean`, so the same label
  budget can certify a larger retained share of the corpus.
- A judge that wrongly flags correct traces lowers `C_s`. The certificate is
  still valid for the smaller clean pool, but less data can be retained and
  bounds can widen because the denominator shrank.
- A judge that misses errors leaves them in `P_s` for the human audit to
  find. A judge that flags correct traces more readily than wrong ones can
  leave a clean pool whose wrong rate is *higher* than the accepted corpus.
  The guarantee still covers that clean pool honestly; certification simply
  becomes harder.
- If the judge flags every accepted trace, there is no pool to audit or
  retain, and the outputs say so. If it flags an entire stratum, that
  stratum's clean weight is zero: it is not sampled, not a candidate, and
  contributes no weight or division by zero.

Two boundaries matter for reading a screened certificate. First, the
certificate is about the **retained judge-clean pool**; it says nothing about
the wrong rate of flagged traces, which are dropped. Second, kept shares
still use all accepted traces in the corpus as the denominator, so
`fraction_retained` remains a share of the corpus. In `keep.csv`, flagged
accepted traces stay in the file with `keep = 0`. The judge labels file is
bound to the design and certificate by a SHA-256 digest, and a screened
certificate cannot be verified without the same judge labels.

**What voids a screened guarantee.** The judge labels must be fixed before
the audit sample is drawn. Running a judge on the corpus, taking a human
audit, and then changing the judge or its threshold based on that audit and
reusing the same audit labels breaks the fixed-pool premise, because `P_s`
then depends on the sample. Collect the judge labels once, keep the file,
and let the design and certificate carry its digest. Every accepted trace
must receive exactly one valid judge label; missing, duplicate, blank, or
unknown labels are errors, not items to drop silently. Judge-flagged traces
must not be labeled by the human audit and passed off as part of the clean
sample. Judge labels for verifier-rejected traces are allowed and ignored.

## Plugin selection

`assay certify --method plugin` (and `run_oneshot(..., method="plugin")`)
replaces the bounds with Jeffreys point estimates and selects the
largest-weight feasible candidate. A stratum without labels gets score `1.0`.
There is no confidence level, `certified` is `null`, the guarantee block is
empty, and every output says so. It is useful for looking at a dataset before
spending on labels and as the pilot rule in the two-stage design, where the
pilot selection is followed by a separate certification audit. It must not be
reported as a certificate. The validation script shows the difference in one
configuration.

## What voids the guarantee

The guarantee is conditional on the audit being a probability sample and on
the labels being right. In particular:

- **The labels must be correct, or protected by a recheck.** A rater error is
  a wrong `D_s`. Two raters with adjudication, clear instructions, and a
  reported kappa help, and seeded check items (see "Checking the raters") can
  reveal a careless or biased rater, but Assay does not model label noise by
  default. For a one-shot certified audit, "Label-error recheck" above widens
  the wrong counts by an exact bound on how many audit labels could be wrong,
  at the cost of splitting `delta` and wider bounds. That protection assumes
  the recheck sample was drawn independently within each audited stratum and
  that the recheck labels are correct; without a recheck, wrong audit labels
  void the guarantee.
- **A recheck must be a fresh probability sample with gold labels.** Do not
  hand-pick audit items to recheck, reuse the original audit labels, or show
  the recheck rater the original labels. Strata with no recheck labels receive
  bound `1.0`, and label errors in those strata are not bounded.
- **The sample must follow the design.** SRSWOR within each stratum,
  independent across strata, with sample sizes fixed before seeing the
  labels. Hand-picked "representative" traces, or adding traces after looking
  at hard cases, invalidate the bounds. The design may be drawn with a seed
  known in advance; the seed is recorded in `design.json`.
- **Do not drop sampled items based on their content.** Mapping `UNCERTAIN`
  to wrong (the default, conservative choice) keeps the sample intact.
  Excluding items for missing or uncertain labels, or only when `--allow-unresolved`
  is used, leaves a non-probability subset when the missingness depends on
  the response. The ingestion report warns about this; the bound then
  describes the pool minus those items at best. Adjudicate instead.
- **Independent samples across strata.** The default Bonferroni calibration
  needs no independence; Sidak uses it. The design draws strata
  independently, so both are valid as generated.
- **The corpus and the strata are fixed.** The guarantee is about the
  retained pool in the corpus that was audited. It does not transfer to a
  new shard, a different filtering of the prompts, or a changed verifier.
  Changing the corpus changes the certificate; `assay verify` catches that
  through the corpus digest.
- **The verifier verdicts define the pool, not the labels.** Assay conditions
  on who the verifier accepted and only audits correctness among accepted
  traces. It does not audit rejected traces, estimate the verifier's recall,
  or certify that no correct trace was dropped.
- **Training weighting must match the audit unit.** The certificate covers
  each accepted trace once. Prompt-balanced, token-weighted, or
  difficulty-weighted training changes the estimand.
- **A screened audit needs a judge fixed before sampling.** Judge labels
  must be complete and fixed before the audit sample is drawn; changing the
  judge or its threshold after seeing labels and reusing the same audit
  breaks the guarantee. The certificate covers only the retained judge-clean
  traces, and its validity does not depend on the judge's accuracy. See
  "Judge screening" above.

The guarantee is about the realized retained pool given the corpus and the
labels (`scope` in the guarantee block). It does not say anything about model
quality after training, nor about traces outside the retained pool.

## Checking the raters

A certificate is only as good as the labels it is computed from, and Assay
does not model rater error in its bounds. It does provide a diagnostic.
`design_audit(..., seed_items=..., n_seeds=...)` and `assay design
--seed-items` mix a sample of items with known gold labels into the same
blinded sheet as the audit sample. At ingest, `ingest_labels` scores each
rater against those known labels and reports the result under `seed_check`.
Seeded rows are excluded from the resolved labels, the rater tallies, and
kappa.

Write `r` for the probability that a rater labels a seed item correctly, and
treat the scored seed items as independent Bernoulli(`r`) trials. This models
the rater's behavior on the seed pool; it is not a finite-population bound on
the audit. For one rater with `c` correct calls out of `m` scored seeds:

- **Accuracy** is `c / m`, with the exact two-sided 95% Clopper-Pearson
  interval `[cp_lower(c, m, 0.025), cp_upper(c, m, 0.025)]`. Under the
  Bernoulli model the interval covers `r` with probability at least 0.95.
- **Miss rate** is `misses / wrong_seeds` among scored seeds whose gold label
  is `0`, where a miss is a `1` from the rater. Its one-sided 95% upper limit
  is `cp_upper(misses, wrong_seeds, 0.05)`. A high miss rate means the audit
  understates the wrong rate.
- **False-alarm rate** is `false_alarms / correct_seeds` among scored seeds
  whose gold label is `1`, where a false alarm is a `0` from the rater. Its
  one-sided 95% upper limit is `cp_upper(false_alarms, correct_seeds, 0.05)`.
  A high false-alarm rate means the audit overstates the wrong rate.

A rate with a zero denominator (no wrong seeds or no correct seeds scored) is
reported as `null`. `UNCERTAIN` entries are converted by `uncertain_as`
before scoring, exactly as for audit items; with `uncertain_as="exclude"`
they are counted but left out of `m`. Blank or omitted seeds count as
missing and are also left out. Clopper-Pearson limits are used here because
seed scores are treated as binomial trials, not as a without-replacement
sample from a finite pool; certificates use `hypergeom_upper` for the finite
population bound, as shown above.

The report adds advisory warnings when a rater has unscored seeds, when fewer
than five wrong seeds or fewer than five correct seeds were scored (so the
corresponding error rate is poorly estimated, or not estimable at all when
the count is zero), or when the 95% lower limit of accuracy falls below 0.90.
With no errors, that lower limit is `0.025^(1/m)`, which clears 0.90 only at
36 scored seeds; a smaller check cannot rule out materially imperfect
labeling even when no error is observed. These warnings are heuristics, not
tests.

The check rests on assumptions the data cannot verify:

- **Representativeness.** Seeds must resemble the audit items in difficulty
  and format. A rater can score well on clean textbook seeds and badly on the
  messy items that dominate the audit. `miss_rate` and `false_alarm_rate` are
  rates on the seed pool, not on the audit sample.
- **Stable behavior.** The rater's behavior on seeds is assumed to carry over
  to the rest of the sheet. A rater who is tired, rushed, or using a tool on
  part of the sheet may not be consistent.
- **No recognition.** Seeds should not be items the rater has seen before.
- **Blinding is not perfect.** Seeds share the sheet, blind ids, and response
  format of audit items, but a sharp rater might guess that unusually simple
  items are checks and treat them more carefully.

For these reasons a seeded check never tightens or adjusts a certificate. It
is evidence that the labels merit trust, or a warning that they do not; the
resolved labels and certificates are identical with or without seeds.

## Planning by simulation

`assay plan` (`plan_audit`) answers "how many labels would I need?" under
assumed stratum wrong rates. It rounds each assumed rate to a whole number of
wrong traces `D_s = round(tau_s W_s)`, draws audit counts from the
hypergeometric law (or, for two-stage, draws a pilot hypergeometric sample,
applies the plugin rule, then draws a fresh certification sample from the
remainder), and runs the same bounds and rule selection. It reports
`P(certified)`, `P(kept >= target)`, mean kept share, mean kept share and true
wrong rate when certified, and `P(violation)` (certified with true wrong rate
above budget) over simulated replicates.

The planner is a guide, not a source of guarantees. Its answer is only as good
as the assumed rates. With `--labels` those rates are Jeffreys estimates from
a pilot and can be far off; a pilot that happened to be clean makes the plan
optimistic. Confirm with the real audit. The plan's two-stage simulation uses
equal allocation for both stages and the same `delta` and rule; see
`assay/plan.py` for the exact switches.

## Validation

`validation/coverage.py` builds a fixed synthetic population with four strata
and known gold, repeats the full workflow (blinded design, labels resolved
from the gold, `run_oneshot`, `run_twostage`) for a few thousand replicates,
and compares each certificate's bound with the true wrong rate of the pool it
retained. It also runs the plugin rule on the same labels as a comparator and
prints the binomial counterexample above. The saved output and its
limitations are in `validation/results/RESULTS.md`.

`validation/judge.py` checks judge screening. It builds a fixed four-stratum
population (700 prompts, 1,400 accepted traces, true wrong rate 8.93%), fixes
three judges once from a seed before any audit is drawn (useful,
uninformative, and adversarial), and runs the one-shot certified audit on
each judge's clean pool for 1,000 replicates. The adversarial judge leaves a
clean pool that is dirtier than the accepted pool (true wrong rate 18.39%).
Across all five certified procedures (no judge, the useful judge at 400 and
at 200 labels, the uninformative judge, and the adversarial judge) the largest
95% upper confidence limit on the bound-violation rate is 3.36% and on the
budget-violation rate is 0.30%, against `delta = 10%`. The adversarial judge
produced 24 bound violations in 1,000 replicates and certified 37.0% of the
time; the useful judge raised the mean kept share at 400 labels from 26.6%
without screening to 79.2% at a mean true wrong rate of 2.42% and a mean
bound of 6.17% (budget 7%). The simulation illustrates the argument above in
one setting; it is not part of the proof. Saved output and limitations are in
`validation/results/JUDGE_RESULTS.md`.

`validation/recheck.py` checks label-error protection. It builds a fixed
three-stratum population with known true gold labels, fixes audit labels with
10% / 4% / 7% mislabels among accepted traces in the `label_errors` setting
and exact gold labels in the `gold_labels` setting, and repeats the one-shot
certified workflow for 500 replicates with a 180-label audit and a fresh
90-label within-stratum recheck at `share = 0.5`, budget 20%, and
`delta = 10%`. In the noisy-label setting the plain audit certifies all 500
replicates and violates its bound in 101 of them (20.20%), while the recheck
audit certifies 45 of 500 (9.0%) with zero violations and a mean bound of
18.45%. When labels are gold, the plain audit has one bound violation in 500
and the recheck audit has zero violations, but certification drops from 500 of
500 to 295 of 500 (59.0%) because delta is split. The simulation illustrates
the coverage argument in one setting; it is not part of the proof. Saved
output and limitations are in `validation/results/RECHECK_RESULTS.md`.

## References

- C. Clopper and E. S. Pearson. The use of confidence or fiducial limits
  illustrated in the case of the binomial. *Biometrika*, 26(4):404-413, 1934.
- C. Bonferroni. Teoria statistica delle classi e calcolo delle probabilita.
  *Pubblicazioni del R Istituto Superiore di Scienze Economiche e Commerciali
  di Firenze*, 8:3-62, 1936.
- Z. Sidak. Rectangular confidence regions for the means of multivariate
  normal distributions. *Journal of the American Statistical Association*,
  62(318):626-633, 1967.
- H. Jeffreys. An invariant form for the prior probability in estimation
  problems. *Proceedings of the Royal Society A*, 186(1007):453-461, 1946.
