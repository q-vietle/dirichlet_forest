def test_public_api():
    import dirichlet_forest as df

    from dirichlet_forest import (
        DirichletMultinomialBaggingRFClassifier,
        DirichletMultinomialBaggingRFRegressor,
        DirichletWeightedRFClassifier,
        DirichletWeightedRFRegressor,
        check_random_state,
        compute_margin_strength,
        dirichlet_multinomial_counts,
        dirichlet_weights,
        mean_pairwise_error_correlation,
        oob_mask_from_counts,
    )

    assert isinstance(df.__version__, str) and df.__version__

    for name in [
        "DirichletWeightedRFClassifier",
        "DirichletMultinomialBaggingRFClassifier",
        "DirichletWeightedRFRegressor",
        "DirichletMultinomialBaggingRFRegressor",
    ]:
        assert hasattr(df, name)
        assert callable(getattr(df, name))

    # Estimators are instantiable
    _ = DirichletWeightedRFClassifier(n_estimators=3, random_state=0)
    _ = DirichletMultinomialBaggingRFClassifier(n_estimators=3, random_state=0)
    _ = DirichletWeightedRFRegressor(n_estimators=3, random_state=0)
    _ = DirichletMultinomialBaggingRFRegressor(n_estimators=3, random_state=0)

    for fn in [
        dirichlet_weights,
        dirichlet_multinomial_counts,
        oob_mask_from_counts,
        check_random_state,
        compute_margin_strength,
        mean_pairwise_error_correlation,
    ]:
        assert callable(fn)
