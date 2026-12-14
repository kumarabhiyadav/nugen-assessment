#!/usr/bin/env bash
# Sample requests against a running API (make serve).
set -euo pipefail
API=${API:-http://localhost:8000}

echo "== /v1/ask"
curl -s "$API/v1/ask" -H 'content-type: application/json' \
  -d '{"question":"I am salaried with ₹12.6 lakh salary. Do I pay tax under the new regime? Which sections apply?"}' | python3 -m json.tool

echo "== /v1/ask (old-Act section mapping)"
curl -s "$API/v1/ask" -H 'content-type: application/json' \
  -d '{"question":"What replaced section 80D of the 1961 Act, and what are the limits for senior-citizen parents?"}' | python3 -m json.tool

echo "== /v1/notices/explain"
curl -s "$API/v1/notices/explain" -H 'content-type: application/json' -d @- <<'JSON' | python3 -m json.tool
{"notice_text": "Communication of proposed adjustment. On processing of your return for tax year 2026-27, the deduction claimed under Chapter VIII-C is proposed to be disallowed as the return was furnished after the due date specified under section 263(1). You may submit your response within 30 days, failing which the adjustment will be made and intimation issued."}
JSON

echo "== /v1/tax/compare"
curl -s "$API/v1/tax/compare" -H 'content-type: application/json' \
  -d '{"salary":1800000,"sec123_investments":150000,"sec126_health_insurance":25000,"home_loan_interest_self_occupied":200000}' | python3 -m json.tool

echo "== /v1/ask stream"
curl -sN "$API/v1/ask" -H 'content-type: application/json' \
  -d '{"question":"Due date to file return for a non-audit individual?","stream":true}'
