# Methods

This document states what Assay's certified rules assume, what they
guarantee, and how the guarantee is proved. The implementation in
`assay/stats.py`, `assay/certify.py`, and `assay/certificate.py` follows the
definitions here. The test suite checks the small cases, and
`validation/coverage.py` runs the full procedure on a simulated finite
population with known gold labels.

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

- **The gold labels must be correct.** A rater error is a wrong `D_s`. Two
  raters with adjudication, clear instructions, and a reported kappa help,
  and seeded check items (see "Checking the raters") can reveal a careless
  or biased rater, but Assay does not model label noise and does not correct
  for it. If labels are wrong, the certificate is about the rater-labeled
  pool, not the true one.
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
