# Evolutionary vertical-spread discovery MVP (2026-12-08)

Implemented a seeded genetic search over repeatable entry rules for one defined-risk vertical spread per underlying and entry date. The genome controls spread direction, days to expiry, strike moneyness, width, minimum leg volume, maximum loss per lot, and the entry-time ranking rule. The selector only sees the entry-date option chain; expiry outcomes are evaluated separately.

The GA uses tournament selection, uniform gene crossover, per-gene mutation, and elitism. Fitness combines mean return on maximum risk with downside deviation, drawdown, and a lower-tail return term. The chronological runner uses 60% train / 20% validation / 20% test dates by default, and training outcomes are clipped at the training boundary. This is a research MVP; fitness weights and rule ranges remain provisional and need sensitivity analysis.

Current valuation limits: entry premiums are daily closes rather than executable bid/ask prices; expiry underlying is the existing expiry-day proxy rather than official settlement; brokerage, taxes, slippage, margin and market impact are omitted. The MVP is single-position and does not model portfolio overlap or capital allocation. Do not interpret its results as executable performance.

## Discovery-engine research-risk audit (2026-12-08)

Audit fixes: sort realized trade returns by expiry date before calculating drawdown; validate cached candidates against entry date, underlying, both contract symbols, leg strikes/premiums/lot sizes and actual expiry; reject nominal/actual expiry mismatches; treat target width and moneyness as ranking targets under the genome limits; constrain validation outcomes to the validation boundary; and build the expiry lookup from the full available history even when entry dates are limited for a quick run. Training outcomes remain clipped to the training boundary.

The original 40-date report's 14 evaluated trades were 9 train, 4 validation, and 1 test. The train segment had 15 selectable dates, but 6 candidates expired after the train cutoff and were purged. Validation had 4 selectable dates. Test had 3 selectable dates, but 2 expiry prices were absent because the quick-run script had built its lookup from the truncated 40-entry-date slice. This last issue is fixed by using the full underlying history for outcome lookup. The search still may produce sparse later segments; the corrected audit rerun on the same dates selected 9 train trades, no validation trades, and 1 test trade for its chosen genome. Such small samples are exploratory only.
