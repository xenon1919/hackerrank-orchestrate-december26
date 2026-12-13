# Token Usage and Cost Report

- **Requests in Run**: 500
- **Provider**: Google (Gemini API via `google-genai`)
- **Generated (UTC)**: 2026-12-13T09:47:11.508165+00:00

## Overall Totals

| Metric | Value |
| --- | ---: |
| Total Model Calls | 2,359 |
| Total Input Tokens | 23,445,781 |
| Total Output Tokens (incl. thinking) | 3,122,838 |
| Total Thinking Tokens | 1,447,540 |
| Total Tokens | 26,568,619 |
| Average Tokens per Request | 53,137.24 |
| Estimated Total Cost (USD) | $14.8408 |
| Estimated Cost per Request (USD) | $0.029682 |

## Breakdown by Model

| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Req | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google | `gemini-2.5-flash` | 2,359 | 23,445,781 | 3,122,838 | 26,568,619 | 53,137.24 | $14.8408 |

## Breakdown by Pipeline Phase

| Phase | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| campaign_agent | `gemini-2.5-flash` | 1,850 | 20,465,158 | 2,836,592 | 23,301,750 | $13.2310 |
| evaluator | `gemini-2.5-flash` | 500 | 2,956,891 | 281,318 | 3,238,209 | $1.5904 |
| media_inspection_live | `gemini-2.5-flash` | 9 | 23,732 | 4,928 | 28,660 | $0.0194 |

## Pricing Assumptions

- `gemini-2.5-flash`: $0.30 / 1M input tokens, $2.50 / 1M output tokens (including thinking tokens).
- `gemini-2.5-pro`: $1.25 / 1M input tokens, $10.00 / 1M output tokens (including thinking tokens).
- Cost is computed per API call from actual `usage_metadata` token counts recorded during the run.
