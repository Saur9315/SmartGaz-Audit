# Data & Features — local review proposal (not merged)

Base: 3cbf176223f58edb148c472ab072a42ee4f4e065. Synthetic fixtures only.

1. K=60 in default and KBP configs; this follows the proposed monthly capacity,
   not the final 54+6 selection algorithm. Gas price is optional and positive;
   do not silently adopt the business-case example (77.87 KZT/m3).
   The archived DEMO injected-pattern recall benchmark stays explicitly at K=100
   to reproduce the existing artifact; the operational budget is K=60. KBP
   follows its operational K unless an evaluation cutoff is configured. A new
   K=60 benchmark must be separately computed and labeled, not relabel old metrics.
2. Draft 13-sector vocabulary and exact normalized dictionary. Real 866 labels
   are not available/verified; obtain reviewed non-sensitive vocabulary and
   business mapping from the data owner. Unknown stays unknown; peer deviation
   within region+sector, minimum 30 valid records, no sparse/unknown fallback.
   Registry snapshot cutoff does not establish actual availability date.
3. Draft pre-scoring gate checks accepted form-310 manifest and expected cohort,
   flags negative/invalid/duplicate or missing monthly records, outputs errors
   and eligible IDs separately. True zero is not a data error. Use the returned
   eligibility BEFORE computing ranking, not just filter UI afterward; exclude
   bad records from sector references as appropriate. This is not wired into
   existing production ranking yet: coordinate with Sauryk/Ali/Product on active
   cohort, lookback, accepted manifest and report interface. Historical data
   correction and partial meter negatives require converter-stage validation.
4. T6 confirmed_m3 and visit_type await schema agreement. Example proposal:
   visit_type = ranked/random; confirmed_m3 nullable nonnegative, mandatory for
   confirmed violation and absent for unknown/unreachable; agree on no-violation
   zero versus missing. No actual label, validation schema or demo file changed.
5. Accounting recalc_m3 is not evidence of confirmed m3: revisions may correct
   billing, meter readings and prior periods. Require matched completed inspection
   records and attributable evidence before validating any proxy. Testing only the
   absence of fabricated labels, not correlation on real data.

Review changes before any team merge. No personal data, raw files, model results
or external distribution. Existing main and public app untouched.
