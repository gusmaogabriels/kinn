# Infer hidden surface coverage

For A + ∗ ⇌ A∗, the synthetic experiment measures only bulk A. Supply the initial state, fit the adsorption and desorption rates with adaptive covariance weighting, and inspect the predicted occupied and vacant site fractions.

![Infer hidden surface coverage. Curves and samples are described below.](_static/examples/adsorption.svg)

The fit predicted an occupied site fraction of 0.4875 at 1 s. The maximum sampled site-balance error was 2.2e-16. Bulk A and the vacant-site fraction overlap for this initial condition.

## Run the example

Install the release with `python -m pip install kinnlib==1.0`. From an empty working directory, run:

```sh
kinn example --kind adsorption --mode inverse --method mle --output adsorption.json
kinn validate adsorption.json
kinn run adsorption.json --output adsorption-result.json
```

## Train with Python

```python
import json
from pathlib import Path

from kinn import solve

problem = json.loads(Path("adsorption.json").read_text())
result = solve(problem)
Path("adsorption-result.json").write_text(json.dumps(result, indent=2))
print(result["status"], result["rate_constants"])
print(result["species"], result["predictions"][0]["states"][-1])
```

This example converged locally with kinnlib 1.0 on CPU. The downloadable files contain the inputs and full output used for this figure.

{download}`Example input <_static/examples/adsorption.json>` · {download}`Local run output <_static/examples/adsorption-result.json>`
