#!/usr/bin/env python3
"""Merge tinyeval shard outputs (raw sums) into the final table."""
import json, sys, math
sh = [json.load(open(p)) for p in sys.argv[2:]]
n = sum(s["tokens"] for s in sh); out = {"stories": sum(s["stories"] for s in sh), "tokens": n, "models": []}
for k in range(3):
    m = [s["models"][k] for s in sh]; nll = sum(x["nll_sum"] for x in m) / n
    out["models"].append({"quant": m[0]["quant"], "weights_mb": m[0]["weights_mb"], "cross_entropy": round(nll, 4), "perplexity": round(math.exp(nll), 3),
        "top1_agree_with_f32": round(sum(x["agree"] for x in m) / n, 4), "mean_kl_nats": round(sum(x["kl_sum"] for x in m) / n, 6)})
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
