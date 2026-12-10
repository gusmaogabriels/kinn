# Replay a published trajectory

Evaluate a saved neural network from the [original KINNs study](https://arxiv.org/abs/2011.14473). The homogeneous forward case uses two initial conditions and a single pair of known rate constants. The release includes the checkpoint and mechanism.

## Evaluate the checkpoint

```sh
python -m pip install kinnlib==1.0
kinn reproduce run trainer_fwd_0_alpha13 --output paper-example
```

Use a new output directory. The command evaluates the saved weights, reconstructs the reference trajectories and exports both datasets.

## Inspect the two trajectories

```python
import csv
import json
from pathlib import Path

output = Path("paper-example")
result = json.loads((output / "result.json").read_text())
print(result["id"], result["rate_constants"])
for path in sorted(output.glob("trajectory-*.csv")):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    print(path.name, len(rows), "samples")
```

The local run returned rate constants of 10 and 1 and wrote `trajectory-1.csv` and `trajectory-2.csv`. Each CSV contains the reference solution, the neural prediction and their derivative information. This example checks the archived model at its saved weights. To train a model from its initial parameters, start with [the forward tutorial](forward.md).
