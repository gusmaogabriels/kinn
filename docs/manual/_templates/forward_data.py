def train_forward(problem):
    """Fit each trajectory at fixed rates. Score withheld measurements after training."""
    import jax
    import jax.numpy as jnp
    import optax
    from kinn.basis import model, nn
    from kinn.rkinn import ACTIVATIONS

    size = len(problem["species"])
    architecture = problem["surrogate"]
    kinetics = model(jnp.asarray(problem["stoichiometry"]), nobs=size)
    log_rates = [jnp.log(jnp.asarray(problem["rate_constants"]))]
    settings = problem["training"]
    optimizer = optax.adam(settings["learning_rate"])
    predictions = []

    for row in problem["datasets"]:
        net = nn([[1, *architecture["layers"], size]],
                 [ACTIVATIONS[name] for name in architecture["activations"]], nn_scale=0.3)
        times = jnp.asarray(row["times"])[:, None]
        measured = jnp.asarray(row["values"])
        grid = jnp.asarray(row["collocation_times"])[:, None]

        def loss(weights):
            concentration = net.batched_state(weights, grid)
            derivative = net.diff_state(weights, grid)[:, :, 0]
            residual = derivative - kinetics.batched_eval(log_rates, [concentration])
            misfit = net.batched_state(weights, times) - measured
            return jnp.mean(misfit**2) + settings["physics_weight"] * jnp.mean(residual**2)

        def step(_, carry):
            weights, state = carry
            updates, state = optimizer.update(jax.grad(loss)(weights), state, weights)
            return optax.apply_updates(weights, updates), state

        start = net.params[0]
        weights, _ = jax.lax.fori_loop(0, settings["steps"], step, (start, optimizer.init(start)))
        future = row["future"]
        output = {"training_loss": float(loss(weights)), "future_times": future["times"],
                  "future_observations": future["values"], "future_predictions": [], "future_rmse": None}
        if future["times"]:
            predicted = net.batched_state(weights, jnp.asarray(future["times"])[:, None])
            output["future_predictions"] = predicted.tolist()
            output["future_rmse"] = float(jnp.sqrt(jnp.mean((predicted - jnp.asarray(future["values"]))**2)))
        predictions.append(output)

    return {"status": "completed", "steps": settings["steps"], "species": problem["species"],
            "rate_constants": problem["rate_constants"], "predictions": predictions}
