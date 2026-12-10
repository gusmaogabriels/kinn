# Forward and inverse playgrounds

Explore A ⇌ B ⇌ C from both directions. Each frame has its own experiment, training controls, and Python download.

[Predict concentrations with known rates](#forward) · [Estimate rates from observations](#inverse)

(forward)=
## Forward: predict concentrations

Press **Train** in **Forward · Data**. The four rates stay fixed while the network fits the early concentration measurements (circles). Look to the right of the observation window: the faded crosses are future sample measurements withheld from the fit. Compare each cross with the curve of the same color. The purple ticks show where the model checks the kinetic equations, including in the future.

```{include} _includes/playground-export.inc
```

```{raw} html
<div class="kinn-playground" data-preset="forward"></div>
<p><a href="https://www.gabrielgusmao.com/blog/kinns-playground/#rxn=serial&amp;mode=fwd&amp;algo=manual&amp;colloc=latin&amp;te=2.5">Open the full-page forward playground</a></p>
```


(inverse)=
## Inverse: estimate rate constants

For the same A ⇌ B ⇌ C sequence, start with observed concentrations and estimate the four directional rate constants. Set the noise to zero for a first fit, press **Train**, then raise the noise and compare your estimates.

```{include} _includes/playground-export.inc
```

```{raw} html
<div class="kinn-playground" data-preset="inverse"></div>
<p><a href="https://www.gabrielgusmao.com/blog/kinns-playground/#rxn=serial&amp;mode=inv&amp;algo=mle&amp;colloc=latin">Open the full-page inverse playground</a></p>
```

