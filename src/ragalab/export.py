import numpy as np
import torch

from .data import CACHE
from .drone import examples, learn
from .fusion import MODELS, fit
from .listener import cnn
from .quiz import labels
from .temporal import network, predict
from .windows import arrays


def export_net(name):
    net = network(name == "joint")
    source = "temporal-2400.pt" if name == "cnn" else "joint-4800.pt"
    net.load_state_dict(
        torch.load(CACHE / source, map_location="cpu", weights_only=True)
    )
    net.eval()
    with torch.no_grad():
        m = {
            "embed": net[0].weight.numpy(),
            "out": net[-1].weight.T.numpy(),
            "bias": net[-1].bias.numpy(),
        }
        for i in range(4):
            conv, bn = net[4 * i + 1], net[4 * i + 2]
            multiplier = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            m[f"w{i}"] = (conv.weight.flatten(1).T * multiplier).numpy()
            m[f"b{i}"] = (bn.bias - multiplier * bn.running_mean).numpy()
    seq = np.random.default_rng(65).integers(0, 49, (3, 1125))
    np.testing.assert_allclose(cnn(m, seq), predict(net, seq, "cpu"), atol=1e-4)
    return m


def build(names):
    model = {}
    for name in names:
        if name in ("cnn", "joint"):
            model[name] = export_net(name)
        else:
            with np.load(CACHE / MODELS[name]) as d:
                model[name] = {k: d[k] for k in d.files if k != "logits"}
    _, y, k, g = arrays("validation")
    coef, _ = fit(names, y, k, g)
    x, t, *_ = map(np.array, zip(*examples("train")))
    model["config"] = {
        "names": np.array(names),
        "labels": np.array(labels()),
        "scales": coef,
        "sa": learn(x, t, 20.0),
        "temperature": 1.0,
        "acoustic": 1.0,
        "wrong": 1.0,
    }
    return model


def save(path, model):
    out = {}
    for group, m in model.items():
        for k, v in m.items():
            value = np.asarray(v)
            if value.size > 100000:
                value = value.astype(np.float16)
            out[f"{group}/{k}"] = value
    np.savez_compressed(path, **out)


if __name__ == "__main__":
    save(CACHE / "listener.npz", build(["poly", "joint"]))
