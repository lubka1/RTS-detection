"""ImageNet weights for the custom ResNet encoders (custom_models/classification, layer names '<prefix>_...').

The custom ResNet-50 / ResNet-34 / ResNet-18 are the MXNet-converted ResNets of qubvel/classification_models with a
name prefix ('one' for 'resnet50', 'resnet34' and 'resnet18', 'mid' for 'midresnet50'), so their ImageNet weights are that package's files,
copied layer by layer by name (every layer with weights except the input normalisation bn_data).

First convolution (conv0, 7 x 7 x 3 x 64 in ImageNet), adapted to the number of input channels C:
  * input that contains the colour bands (rgb_idx = positions of B04, B03, B02): the ImageNet red / green / blue
    filters go to these three channels, all other channels start at zero. At the start the encoder sees the
    true-colour image exactly as in ImageNet; the other channels are learned from zero.
  * input without colour bands (the Sentinel-1 + DEM branch of middle / late fusion): every channel gets the mean
    of the three ImageNet filters, scaled by 3 / C so the response keeps the ImageNet magnitude.
bn_data keeps its initial values (it normalised 0-255 RGB in ImageNet; our inputs are already standardised with
the training statistics, see data_utils.py). The whole network is then trained end to end (nothing frozen).
"""
import h5py
import numpy as np
from tensorflow import keras

RELEASE = "https://github.com/qubvel/classification_models/releases/download/0.0.1/"
FILES = {"resnet50": ("resnet50_imagenet_1000_no_top.h5", "db3b217156506944570ac220086f09b6"),
         "resnet34": ("resnet34_imagenet_1000_no_top.h5", "8caaa0ad39d927cb8ba5385bf945d582"),
         "resnet18": ("resnet18_imagenet_1000_no_top.h5", "318e3ac0cd98d51e917526c9f62f0b50")}
PREFIX = {"resnet50": "one", "resnet34": "one", "resnet18": "one", "midresnet50": "mid"}   # backbone -> name prefix
ARCH = {"resnet50": "resnet50", "resnet34": "resnet34", "resnet18": "resnet18", "midresnet50": "resnet50"}

_weights = {}


def imagenet_weights(arch="resnet50"):
    """{layer name: [arrays]} of the ImageNet ResNet `arch` (downloaded once to ~/.keras/models)."""
    if arch not in _weights:
        fname, md5 = FILES[arch]
        path = keras.utils.get_file(fname, RELEASE + fname, cache_subdir="models", file_hash=md5)
        dec = lambda s: s.decode() if isinstance(s, bytes) else s
        _weights[arch] = {}
        with h5py.File(path, "r") as f:
            g = f["model_weights"] if "model_weights" in f else f
            for name in map(dec, g.attrs["layer_names"]):
                names = [dec(w) for w in g[name].attrs["weight_names"]]
                if names:
                    _weights[arch][name] = [np.array(g[name][w]) for w in names]
    return _weights[arch]


def first_conv(kernel, n_channels, rgb_idx=None):
    """ImageNet conv0 kernel (7, 7, 3, 64) -> (7, 7, n_channels, 64), see top of file."""
    new = np.zeros(kernel.shape[:2] + (n_channels, kernel.shape[3]), kernel.dtype)
    if rgb_idx is not None:
        for rgb, channel in enumerate(rgb_idx):           # ImageNet channel order: red, green, blue
            new[:, :, channel] = kernel[:, :, rgb]
    else:
        new[:] = kernel.mean(axis=2, keepdims=True) * 3.0 / n_channels
    return new


def load_imagenet_resnet50(backbone, backbone_name, rgb_idx=None):
    """Copy the ImageNet weights into a custom ResNet backbone (ResNet-50, -34 or -18, in place)."""
    prefix = PREFIX[backbone_name] + "_"
    weights = imagenet_weights(ARCH[backbone_name])
    loaded, missing = 0, []
    for layer in backbone.layers:
        if not layer.weights:
            continue
        name = layer.name[len(prefix):] if layer.name.startswith(prefix) else layer.name
        if name == "bn_data":
            continue
        if name not in weights:
            missing.append(layer.name)
            continue
        w = weights[name]
        if name == "conv0":
            w = [first_conv(w[0], layer.get_weights()[0].shape[2], rgb_idx)]
        layer.set_weights(w)
        loaded += 1
    if missing:
        raise ValueError(f"no ImageNet weights for layers {missing[:5]} ... of {backbone_name}")
    first = (f"ImageNet R/G/B filters on input channels {list(rgb_idx)} (B04/B03/B02), zeros elsewhere"
             if rgb_idx is not None else "mean ImageNet filter on every channel")
    print(f"[INFO] {backbone_name}: ImageNet weights in {loaded} layers; first layer: {first}")
