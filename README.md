### 1.1 Token Budget & Truncation (Offline)

| Format | Mode | Chars | Words | Tokens | Chars/Token |
| --- | --- | --- | --- | --- | --- |
| English | offline | 126 | 19 | 21 | 6.0 |
| JSON | offline | 85 | 1 | 41 | 2.07 |
| Java | offline | 92 | 17 | 28 | 3.29 |

Cutoff checks:

| Case | OK | Status | Error |
| --- | --- | --- | --- |
| mid-JSON cutoff | False | incomplete | Expecting ',' delimiter: line 1 column 59 (char 58) |
| status==incomplete | False | incomplete | status==incomplete |

### 1.2 Lost in the Middle (Offline Mock)

| Needle Position | Trials | Accuracy |
| --- | --- | --- |
| 0% | 2 | 100.0% |
| 25% | 2 | 100.0% |
| 50% | 2 | 50.0% |
| 75% | 2 | 100.0% |
| 100% | 2 | 100.0% |

### 1.3 Temperature & Top-p Matrix (Local Softmax Simulator)

Local softmax + top-p JSON validity matrix (`temp`/`top_p` are ignored on Gemini 3.5+):

| Temp | Top-p | Valid | Trials | Valid Rate |
| --- | --- | --- | --- | --- |
| 0.2 | 0.9 | 40 | 40 | 100.0% |
| 0.7 | 0.9 | 40 | 40 | 100.0% |
| 1.2 | 0.95 | 39 | 40 | 97.5% |
| 1.5 | 1.0 | 29 | 40 | 72.5% |

### 1.3 Citation Guard (Offline Mock)

| Mode | Case | Outcome | Response Preview |
| --- | --- | --- | --- |
| naive | answerable | ungrounded_answer | Service A supports 100 requests per minute. |
| naive | unanswerable | hallucinated_citation | Service B offers a 99.9% SLA with 10% credit [doc:D99]. |
| strict | answerable | grounded_answer | Service A supports up to 100 requests per minute [doc:D1]. |
| strict | unanswerable | correct_refusal | Insufficient information in the provided documents to answer |
