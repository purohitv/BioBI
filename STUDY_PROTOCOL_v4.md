# Preregistered Confirmatory Study Protocol (v4)

## 1. Study Objective
Determine whether persistent versus reshuffled social partners alter the magnitude, repeatability, and temporal retention of individual behavioral differences in initially cloned reinforcement-learning agents (`theta_1(0) = ... = theta_8(0) = theta_0`) within a custom 2D visual foraging-and-coordination Markov game adaptation.

## 2. Primary Research Questions & Hypotheses
1. **Question 1 — Development (Primary Contrast 1):**
   - *Question:* Do persistent dyadic partners (`persistent_dyads`) and matched-density reshuffled dyadic partners (`reshuffled_dyads`) produce different levels of individual behavioral differentiation at the developmental endpoint?
   - *Primary Comparison:* Paired population-block difference `Delta_ICC = ICC(persistent_dyads) - ICC(reshuffled_dyads)` of the construct-validated social engagement measure (Step 5), reported alongside between-agent variance (`V_between`), within-agent variance (`V_within`), and population mean behavior.
   - *Secondary Contextual Comparisons:* `well_mixed` (8-agent shared arena) and `random_suppression` (8-agent shared arena with 50% stochastic beam failure) serve strictly as secondary reference benchmarks, not co-primary hypotheses.

2. **Question 2 — Retention (Primary Contrast 2):**
   - *Question:* Within `persistent_dyads`, does replacing familiar partners alter established behavioral profiles compared with matched sham continuation?
   - *Primary Comparison:* Population-level paired difference `Delta_MAD = MAD(partner_swap) - MAD(sham_original)` in Mean Absolute Behavioral Change (`MAD = mean_i |y_{i,post} - y_{i,pre}|`) from the common pre-intervention checkpoint, where `partner_swap` is evaluated across three mutually edge-disjoint replacement matchings excluding original partners:
     - `swap_M1`: `[(0,2), (1,3), (4,6), (5,7)]`
     - `swap_M2`: `[(0,4), (1,5), (2,6), (3,7)]`
     - `swap_M3`: `[(0,7), (1,6), (2,5), (3,4)]`
   - *Complementary Outcomes:* Within-population rank-order correlations (`Spearman rho`, `Pearson r`) across developmental and continuation checkpoints, locomotor activity (`true_displacement_rate` and unique area coverage), and exact position of observed 4-dyad asymmetry within all `105` perfect matchings of 8 agents.

## 3. Continuation Design Matrix
| Developmental Condition | Main Continuation Branches |
| :--- | :--- |
| `persistent_dyads` | `sham_original` (original partners); `swap_M1`, `swap_M2`, `swap_M3` (replacement partners) |
| `reshuffled_dyads` | `continue_reshuffling` (continues episode-by-episode random re-pairing) |
| `well_mixed` | `continue_mixing` (continues 8-agent shared arena mixing) |
| `random_suppression` | `continue_suppression` (continues 8-agent shared arena with 50% beam suppression) |

## 4. Interpretation of Positive and Negative Results
- **Positive Developmental Result:** `Delta_ICC > SESOI` (smallest effect size of interest) accompanied by increased `V_between` (rather than merely reduced `V_within`), or significant excess asymmetry against the 105-matching reference distribution (`p < 0.05`).
- **Negative / Equivalence Developmental Result:** Both `persistent_dyads` and `reshuffled_dyads` develop nonzero repeatability (`ICC`) whose difference `Delta_ICC` falls within prespecified equivalence bounds, establishing that individual behavioral differentiation emerges autonomously from path-dependent reinforcement learning rather than partner persistence.
- **Positive vs. Negative Retention Result:** `MAD(partner_swap) > MAD(sham_original)` (`p < 0.05`) indicates partner-dependent behavioral plasticity; equivalence (`Delta_MAD` within equivalence bounds alongside preserved rank-order correlation) indicates that established individual behavioral profiles are retained across partner replacement.
