# Lost in the Middle · The Prince, chapters XX–XXVI

The primary run used 10 chunks of up to 1,024 tokens, num_ctx 4,096 and gemma3:4b-it-qat. It was the fastest full-document setting (162.64 s) and had the highest length-matched ROUGE-L (0.0958).

## Source coverage

I divided the 8,785-token excerpt into thirds and manually reviewed three claims per third after generation. See [the audit table](fact_coverage.csv) for the source anchors and Map indices. A claim counts only if the core proposition and direction are preserved. Partial means a related statement without a key condition or consequence. Reversed means the recommendation changes direction. Unseen means the source anchor falls outside the 3,330-token baseline prefix. A match does not certify every example attached to that claim.

| Third | Baseline at 180 words | Map | Raw Reduce | Selected 180 words |
|---|---:|---:|---:|---:|
| Start | 2/3 | 2/3 | 2/3 | 2/3 |
| Middle | Unseen | 3/3 | 3/3 | 2/3 |
| End | Unseen | 3/3 | 3/3 | 1/3 |

Map 1 described fostering factions as advice despite the author's rejection of this strategy. Reduce repeated that mistake. The 180-word selection dropped the sentence. The selected summary preserved preparation as a general idea but lost the specific connection between inadequate preparation and losing a state. It also omitted adapting to circumstances and the call for Italian liberation. Baseline truncation prevents a direct comparison of middle-position recall.

## Reordering test

The original ordered Reduce call served as the control. Two new local calls moved Maps 5 and 6 together while keeping the other eight in relative order. All three inputs had 781 prompt tokens. All used the same model digest, prompt and settings. The two targets were the link between staff choices and judgment, and seeking honest advice. The third middle claim belongs to Map 7, outside the moved pair.

| Pair position | Raw words | Raw targets | Selected targets | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|---:|---:|---:|
| First | 319 | 2/2 | 1/2 | 0.1514 | 0.0303 | 0.0829 |
| Middle | 368 | 2/2 | 2/2 | 0.1500 | 0.0320 | 0.0958 |
| Last | 435 | 2/2 | 0/2 | 0.1724 | 0.0368 | 0.1006 |

All scores use 180 words. The first selection retained the staffing point twice and dropped honest advice. The last selection retained neither point despite the highest ROUGE scores. Sentence selection favors endpoints and central sentences and interacts with draft length. The observed omissions arose during selection. No middle-specific deficit appeared in raw Reduce for these targets. This small post-hoc check with one book, two targets and one run per order cannot establish that chunking eliminates positional bias. The test changes the order of summaries, not the positions of facts in the original book.
