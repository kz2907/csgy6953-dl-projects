"""Score the generations saved by the authors' eval_checkpoints.py with their own Countdown parser."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "egspo-dllm-rl" / "eval"))
from parse_and_get_acc import parse_countdown_answers  # noqa: E402

out = Path(sys.argv[1])
scores = {}
for f in sorted(out.glob("*_generations.json")):
    correct, total, *_ = parse_countdown_answers(json_path=str(f))
    scores[f.name.replace("_0_generations.json", "")] = {"correct": correct, "total": total, "solved": correct / total}
(out / "scores.json").write_text(json.dumps(scores, indent=2))
print(json.dumps(scores, indent=2), flush=True)
