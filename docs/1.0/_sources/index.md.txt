# kinn

**Kinetics-informed neural networks**

kinn fits neural trajectories to closed, isothermal mass-action models. With known rate constants, predict how concentrations evolve. With measured concentrations, fit the trajectory and rate constants together.

## Choose an example

- [Explore forward and inverse kinetics](playground.md). Predict concentrations in one frame and estimate rates in another.
- [Predict a concentration trajectory](forward.md). Compare a trained network with the analytic solution of A ⇌ B.
- [Recover two rate constants](inverse.md). Fit both directions of a reversible reaction from measured concentrations.
- [Infer hidden surface coverage](adsorption.md). Use bulk measurements and a site balance to reconstruct adsorption.
- [Replay a published trajectory](reproduction.md). Evaluate a bundled checkpoint for two initial conditions.

## Forward and inverse kinetics

Consider the reversible reaction A ⇌ B. Start with pure A and a total normalized concentration of one. The curves show the analytic solution for forward and reverse rate constants of 2 and 1 per second.

```{raw} html
<figure class="decay-explorer" aria-labelledby="reaction-caption">
  <figcaption id="reaction-caption"><strong>A ⇌ B from a single initial condition</strong></figcaption>
  <label for="reaction-mode">Problem</label>
  <select id="reaction-mode"><option value="forward">Forward</option><option value="inverse">Inverse</option></select>
  <div class="decay-legend"><span><i class="decay-key-exact"></i>Species A</span><span><i aria-hidden="true" style="border-top:2px dashed var(--brown)"></i>Species B</span></div>
  <svg class="decay-plot" role="img" aria-labelledby="reaction-title reaction-description" viewBox="0 0 500 210">
    <title id="reaction-title">Normalized concentration against time</title>
    <desc id="reaction-description">A falls from 1 toward one third. B rises from 0 toward two thirds. In inverse mode, circles show illustrative sampling times.</desc>
    <path d="M46 33H485 M46 94H485 M46 155H485" class="decay-grid"/>
    <path d="M46 31V155H485" class="decay-axis"/>
    <g><text x="5" y="16">Normalized concentration</text><text x="16" y="37">1.0</text><text x="16" y="98">0.5</text><text x="30" y="159">0</text><text x="42" y="176">0</text><text x="254" y="176">0.5</text><text x="465" y="176">1.0</text><text x="238" y="202">Time (s)</text></g>
    <path class="decay-exact" id="species-a"></path><path class="decay-discrete" id="species-b"></path><g id="observations"></g>
  </svg>
  <output class="decay-result" id="mode-explanation" aria-live="polite">The forward problem holds the two rates fixed and fits the neural trajectory.</output>
</figure>
```

## Run this example locally

Install the package in a Python 3.11 or newer environment. The example uses fixed residual weighting.

```shell
python -m pip install kinnlib==1.0
```

```{raw} html
<div class="highlight-shell notranslate"><div class="highlight"><pre id="mode-commands">kinn example --kind homogeneous --mode forward --method fixed --output problem.json
kinn validate problem.json
kinn run problem.json --output result.json</pre></div></div>
```

Read the [model inputs and CLI reference](cli.md) for input fields, residual tolerances and covariance estimates.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Worked examples

playground
forward
inverse
adsorption
reproduction
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Reference

cli
```
