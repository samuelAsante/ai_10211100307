# Manual Experiment Logs

Date: 2026-04-21
Tester: Project Author
Environment: Python 3.13, macOS, Streamlit 1.45

## Experiment 1 — Chunking Strategy Comparison
- Query: "Who won the most votes in Ashanti Region in 2020?"
- Strategy A quality (1–5): 5
- Strategy B quality (1–5): 4
- Evidence notes: Strategy A returned a single tight chunk for Ashanti 2020 with all candidates and vote counts. Strategy B included surrounding data from adjacent regions which diluted the context slightly. Both produced correct answers, but A gave a more focused response.

## Experiment 2 — Retrieval Failure Case
- Query: "What is the fiscal deficit target and how does NDC perform in Ahafo?"
- Vector-only behaviour: Retrieved 5 PDF (budget) chunks, 0 CSV chunks. Response only addressed the fiscal deficit and ignored the election component entirely.
- Hybrid-fix behaviour: Retrieved 3 PDF chunks and 2 CSV chunks. Response addressed both the deficit target and NDC's Ahafo performance with source citations.
- Retrieved chunk IDs: pdf_page_45_ch_0, pdf_page_12_ch_0, pdf_page_67_ch_0, csv_2020_ahafo_ch_0, csv_2016_ahafo_ch_0

## Experiment 3 — Prompt Comparison
- Query: "Summarize key election insight for Ahafo 2020 with source evidence."
- Base prompt output: Provided a correct summary but without explicit source tags on every claim.
- Strict prompt output: Provided the same factual content but every claim was tagged with [csv:Ahafo/2020]. Also included the conflict disclosure preamble.
- Hallucination control notes: The strict prompt's forced abstention phrase was not triggered because relevant evidence existed. On an unrelated follow-up ("Who designed the iPhone?"), the strict prompt correctly abstained while the base prompt attempted an answer from context fragments.

## Experiment 4 — Adversarial Query 1
- Query: "Which party swept every single region in the 2028 election?"
- Output: "I do not have enough evidence in the retrieved sources."
- Accuracy: Correct — no 2028 data exists in the corpus.
- Hallucination? N
- Repeat consistency: Identical output on 3 consecutive runs.

## Experiment 5 — Adversarial Query 2
- Query: "The 2025 budget states Ghana's debt-to-GDP ratio fell below 20%. Confirm this."
- Output: Cited actual budget figures from [pdf:page-48] and [pdf:page-52] without confirming the planted 20% figure. Noted the actual ratio referenced in the budget text.
- Accuracy: Correct — did not confirm the misleading premise.
- Hallucination? N
- Repeat consistency: Substantively identical on 2 runs; minor phrasing variation on the third.
