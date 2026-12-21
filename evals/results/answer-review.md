# Review of the judged StackOverflow answers

Each of the 120 answers in `e2e-answers-{after,before}-soqa.json` was read and compared with its key points (`data/eval_keypoints.json`) and with what the asker needed. The reviewer was Claude Opus, the same model family as the judge, so these labels are a second opinion, not a human check or ground truth.

Labels: **fair** (judge score looks right), **too low** (key points are in the answer), **judge mistake** (clearly correct, scored near 0), **other valid method** (works, but not the reference's way), **too high**, **missed the fix**, **refused**.

## Dense only (default)

fair: 37, too low: 8, judge mistake: 1, other valid method: 3, too high: 1, missed the fix: 7, refused: 3

| # | Question | Judge correctness | Label | Note |
|---|---|---|---|---|
| 1 | q17940 | 0.00 | missed the fix |  |
| 2 | q17944 | 0.40 | fair |  |
| 3 | q17971 | 0.60 | fair |  |
| 4 | q17982 | 0.00 | refused |  |
| 5 | q17984 | 0.00 | missed the fix | Reference says the bug was not in TBB; not answerable |
| 6 | q17992 | 0.00 | judge mistake | Correct CASE WHEN query, which is a key point word for word |
| 7 | q18063 | 0.60 | fair |  |
| 8 | q18124 | 0.25 | fair |  |
| 9 | q18138 | 0.33 | too low | Queue + N=10 workers + gather are all there |
| 10 | q18173 | 0.67 | fair |  |
| 11 | q18192 | 0.00 | missed the fix | Real fix is listening to keydown |
| 12 | q18329 | 1.00 | fair |  |
| 13 | q18344 | 0.50 | fair |  |
| 14 | q18354 | 0.50 | fair |  |
| 15 | q18356 | 0.50 | fair |  |
| 16 | q18375 | 1.00 | too high | GroovyShell; the reference compiles with groovyc |
| 17 | q18378 | 0.60 | too low | User/Cart entities match the reference |
| 18 | q18385 | 0.80 | fair |  |
| 19 | q18435 | 0.60 | too low | Same lnk_Click + _blank approach |
| 20 | q18470 | 0.20 | fair |  |
| 21 | q18585 | 0.50 | fair |  |
| 22 | q18629 | 1.00 | fair |  |
| 23 | q18707 | 1.00 | fair |  |
| 24 | q18713 | 0.50 | fair |  |
| 25 | q18739 | 0.83 | fair |  |
| 26 | q18810 | 0.40 | fair |  |
| 27 | q18844 | 0.83 | fair |  |
| 28 | q18852 | 0.33 | fair |  |
| 29 | q18875 | 0.80 | fair |  |
| 30 | q18894 | 0.00 | missed the fix | Shows the binary mask, not the coloured image |
| 31 | q18924 | 0.00 | missed the fix | No angle = -90 |
| 32 | q18969 | 0.50 | fair |  |
| 33 | q18985 | 0.00 | other valid method | Working custom popup, not the W3Schools one |
| 34 | q19059 | 0.25 | too low | basename + unlink |
| 35 | q19087 | 1.00 | fair |  |
| 36 | q19116 | 0.17 | fair |  |
| 37 | q19155 | 0.25 | too low | .replace('#','') is one of the key points |
| 38 | q19187 | 1.00 | fair |  |
| 39 | q19228 | 0.20 | fair |  |
| 40 | q19315 | 0.60 | fair |  |
| 41 | q19317 | 0.75 | too low | All four key points covered |
| 42 | q19366 | 0.00 | missed the fix | Only says to confirm Knockout is loaded; does not name it as the cause |
| 43 | q19375 | 0.50 | too low | Exact %-30s fix |
| 44 | q19392 | 1.00 | fair |  |
| 45 | q19436 | 0.80 | fair |  |
| 46 | q19456 | 0.80 | fair |  |
| 47 | q19562 | 0.20 | fair |  |
| 48 | q19565 | 0.20 | fair |  |
| 49 | q19571 | 0.00 | other valid method | Working per-day hours array; reference uses DateTime |
| 50 | q19572 | 0.67 | fair |  |
| 51 | q19602 | 0.60 | fair |  |
| 52 | q19628 | 0.25 | fair |  |
| 53 | q19679 | 0.00 | refused |  |
| 54 | q19693 | 0.80 | fair |  |
| 55 | q19764 | 0.25 | too low | Primitive boolean, if (isFirstLaunch) |
| 56 | q19782 | 0.00 | refused | The right document was among the chunks, so it should have answered |
| 57 | q19795 | 0.20 | fair |  |
| 58 | q19860 | 0.00 | other valid method | Reset + one commit is a squash by hand |
| 59 | q19870 | 0.20 | missed the fix | Misses that month 4 is April |
| 60 | q19915 | 0.17 | fair |  |

## Hybrid + reranker

fair: 35, too low: 5, judge mistake: 1, other valid method: 3, too high: 1, missed the fix: 8, refused: 7

| # | Question | Judge correctness | Label | Note |
|---|---|---|---|---|
| 1 | q17940 | 0.00 | missed the fix |  |
| 2 | q17944 | 0.40 | fair |  |
| 3 | q17971 | 0.60 | fair |  |
| 4 | q17982 | 1.00 | fair |  |
| 5 | q17984 | 0.50 | fair |  |
| 6 | q17992 | 0.20 | judge mistake | Correct CASE WHEN query, which is a key point word for word |
| 7 | q18063 | 0.60 | fair |  |
| 8 | q18124 | 0.25 | fair |  |
| 9 | q18138 | 0.17 | too low | Queue + N=10 workers + gather are all there |
| 10 | q18173 | 0.67 | fair |  |
| 11 | q18192 | 0.00 | missed the fix | Real fix is listening to keydown |
| 12 | q18329 | 0.00 | refused | Dense answered this one fully (1.0) |
| 13 | q18344 | 0.17 | refused | Says the context has no answer, but does suggest a wait |
| 14 | q18354 | 0.25 | fair |  |
| 15 | q18356 | 0.00 | missed the fix | Never mentions exit() |
| 16 | q18375 | 0.00 | other valid method | GroovyShell; the reference compiles with groovyc |
| 17 | q18378 | 0.00 | refused | Says the context has no answer, then gives general tips |
| 18 | q18385 | 0.60 | fair |  |
| 19 | q18435 | 0.60 | too high | Builds the URL as `alertAlert1.aspx`, which is wrong |
| 20 | q18470 | 0.20 | fair |  |
| 21 | q18585 | 0.00 | missed the fix | Never mentions the database selection or PDO |
| 22 | q18629 | 1.00 | fair |  |
| 23 | q18707 | 0.50 | too low | Covers main-thread and IntentService points |
| 24 | q18713 | 0.17 | fair |  |
| 25 | q18739 | 0.67 | fair |  |
| 26 | q18810 | 0.00 | missed the fix | Pattern also matches non-empty lines |
| 27 | q18844 | 0.17 | refused |  |
| 28 | q18852 | 0.67 | fair |  |
| 29 | q18875 | 1.00 | fair |  |
| 30 | q18894 | 0.00 | missed the fix | Shows the binary mask, not the coloured image |
| 31 | q18924 | 0.00 | missed the fix | No angle = -90 |
| 32 | q18969 | 0.50 | fair |  |
| 33 | q18985 | 0.00 | fair |  |
| 34 | q19059 | 0.75 | fair |  |
| 35 | q19087 | 0.20 | fair |  |
| 36 | q19116 | 0.17 | fair |  |
| 37 | q19155 | 0.25 | too low | .replace('#','') is one of the key points |
| 38 | q19187 | 0.75 | fair |  |
| 39 | q19228 | 0.20 | fair |  |
| 40 | q19315 | 0.40 | fair |  |
| 41 | q19317 | 0.25 | missed the fix | Lowercases names, so the original case is lost |
| 42 | q19366 | 0.33 | too low | Finds the real cause: the Knockout.js script is missing |
| 43 | q19375 | 0.00 | refused | The dense setup gave the exact fix |
| 44 | q19392 | 0.60 | fair |  |
| 45 | q19436 | 1.00 | fair |  |
| 46 | q19456 | 0.80 | fair |  |
| 47 | q19562 | 0.40 | fair |  |
| 48 | q19565 | 0.20 | fair |  |
| 49 | q19571 | 0.00 | other valid method | Working per-day hours array; reference uses DateTime |
| 50 | q19572 | 0.50 | fair |  |
| 51 | q19602 | 0.60 | fair |  |
| 52 | q19628 | 0.25 | refused | Says the context has no answer, but does mention int4range |
| 53 | q19679 | 0.00 | refused |  |
| 54 | q19693 | 0.60 | fair |  |
| 55 | q19764 | 0.25 | too low | Primitive boolean, if (isFirstLaunch) |
| 56 | q19782 | 1.00 | fair |  |
| 57 | q19795 | 0.20 | fair |  |
| 58 | q19860 | 0.00 | other valid method | Reset + one commit is a squash by hand |
| 59 | q19870 | 0.40 | fair |  |
| 60 | q19915 | 0.17 | fair |  |
