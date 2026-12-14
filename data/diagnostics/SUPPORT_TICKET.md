**To:** Nugen support (or reply on the careers thread)
**Subject:** Train-time alignment fails on multi-document Llama-3.2-3B runs (developer plan)

Hi team,

I'm working on the candidate exercise. I'm building an Income-tax Act, 2025 expert on Llama-3.2-3B-Instruct, and alignment projects that combine several knowledge documents keep failing with the generic error
`"Train-time alignment failed, please retry or raise a support ticket"` (`gpu_training_completed: false`).
Smaller combinations of the *same* documents succeed.

| alignment_id | docs | words (approx) | result | failed after |
|---|---|---|---|---|
| alignment_01m9v4wxb63rdkrv | 62 | 271k | FAILED | ~14 min |
| alignment_01m9v5tyeq7x172w | 15 | 51k | FAILED | ~2 min |
| alignment_01m9v68ktw00pyv8 | 15 | 51k | FAILED (no benchmark) | ~2 min |
| alignment_01m9v744zxn57sbm | 15 | 51k | FAILED (no benchmark) | ~2 min |
| alignment_01m9v84tc4g7z7xa | 10 | 31k | FAILED (no benchmark) | ~2 min |
| alignment_01m9v8a5wm2rqegb | 14 | 44k | FAILED (no benchmark) | ~2 min |
| alignment_01m9v9b630x3zw56 | 8 | 51k | FAILED (no benchmark) | ~4 min |
| alignment_01m9v63czpvf9trk | 1 | 0.6k | READY | |
| alignment_01m9v6d94h1n0zfk | 5 | 7.5k | READY | |
| alignment_01m9v6mhad42wekk | 1 | 6.5k | READY | |
| alignment_01m9v6s8znmcqsvn | 9 | 37k | READY (deployed as model_01m9v6wccn34tcrp) | |

Every document in the failing runs trains successfully in at least one READY run, so the input files themselves look fine. They are plain UTF-8 text from the Gazette, each at least 500 words. The failures happen with and without a benchmark attached, and only one alignment ran at a time. (I deleted the failed projects to stay under the 10-project limit; the full JSON records are saved and I can send them.)

Could you check the training logs for these IDs? I'd also like to know whether the developer edition has a limit on total tokens per alignment.

Thanks,
Abhinav Yadav (mr.kumarabhinavyadav@gmail.com)
