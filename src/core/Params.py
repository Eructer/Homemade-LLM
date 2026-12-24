def collect_params(**modules) -> dict:
    """
    Gather trainable arrays from named sub-modules into one flat dict.

    Each module must have a .params() method returning {name: array}. Keys look
    like "attention.w_q" or "ffn.layer0.weights".
    """
    out = {}
    for name, module in modules.items():
        for key, arr in module.params().items():
            out[f"{name}.{key}"] = arr
    return out
