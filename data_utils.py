"""Data loading for every fusion type: ONE dataset class (ChipDataset) and ONE batch loader (DataLoader).

Data: the repaired patches in config.DATA_DIR (default data_fixed/), laid out as
    <DATA_DIR>/{train,val,test}/{S1,S2,DEM,Masks}/<chip>.tif
The train/val/test folders are the OLD split (validation and test overlap training on the ground), so the
chips are re-assigned by REGION (UTM zone of the Sentinel-2 file) and no test region is seen in training:
    train : north-western Canada (UTM 7N, 8N, 11N) and northern Taymyr (47N, 48N)
    val   : Alaska North Slope (4N) and Chukotka (1N, 2N)
    test  : lower Lena (51N), Yakutia (52N), Gydan (43N, 44N), western Taymyr (45N)

Channels (choose a preset from CHANNEL_SETS or any list of names):
    B02 B03 B04 B05 B06 B07 B08 B8A B11 B12   Sentinel-2 L2A surface reflectance = (DN - offset) / 10000
    NDVI                                      (B08 - B04) / (B08 + B04) from reflectance, clipped to [-1, 1]
    VV VH                                     Sentinel-1 backscatter (dB)
    slope_deg rel_elev_m                      ArcticDEM (relative elevation stored as (dh + 50) * 300)
The Sentinel-2 offset is 1000 or 0 depending on the scene's processing baseline; it is detected per scene from the
data (see s2_offsets).
Every channel is standardised with the mean / std of the TRAINING-region pixels (computed once and cached in
<DATA_DIR>/norm_stats.json) and clipped to [-8, 8]. Missing values (cloud-masked Sentinel-2, no-data in S1 / DEM)
are set to 0 (= the training mean), only in the affected channels.

Fusion type -> what one sample looks like:
    early          x                     all chosen channels in one input
    middle / late  (x1, x2)              x1 = Sentinel-1 + DEM channels, x2 = Sentinel-2 + NDVI channels
The mask is H x W x 1 float32 (1 = slump). Augmentation is applied once to all channels and the mask together,
before the channels are split into the fusion inputs, so both inputs always get the same flip / rotation.
"""
import glob
import json
import os

import numpy as np
import rasterio
import tensorflow.keras as keras

import config
import utils

S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
ALL_CHANNELS = S2_BANDS + ["NDVI", "VV", "VH", "slope_deg", "rel_elev_m"]
S2_GROUP = S2_BANDS + ["NDVI"]                           # input 2 in middle / late fusion
S1_DEM_GROUP = ["VV", "VH", "slope_deg", "rel_elev_m"]   # input 1 in middle / late fusion

CHANNEL_SETS = {
    "all": ALL_CHANNELS,                                 # 15: Sentinel-1 + Sentinel-2 + NDVI + DEM
    "s2": S2_GROUP,                                      # 11: Sentinel-2 + NDVI only (no-fusion baseline)
    "no_last5": [c for c in ALL_CHANNELS                 # 10: without the 5 channels ranked last by Fisher
                 if c not in ("B05", "B06", "B07", "VH", "rel_elev_m")],
    "s2_s1": S2_GROUP + ["VV", "VH"],                    # 13: Sentinel-2 + NDVI + Sentinel-1 (no DEM)
    "s2_dem": S2_GROUP + ["slope_deg", "rel_elev_m"],    # 13: Sentinel-2 + NDVI + DEM (no Sentinel-1)
}

REGION_OF_EPSG = {32607: "train", 32608: "train", 32611: "train", 32647: "train", 32648: "train",
                  32604: "val", 32601: "val", 32602: "val",
                  32651: "test", 32652: "test", 32643: "test", 32644: "test", 32645: "test"}
CLIP = 8.0


def resolve_channels(channels="all"):
    """Preset name (see CHANNEL_SETS), or a list of channel names -> list of names in standard order."""
    if channels is None:
        channels = "all"
    if isinstance(channels, str):
        channels = [channels]
    if len(channels) == 1 and channels[0] in CHANNEL_SETS:
        return list(CHANNEL_SETS[channels[0]])
    unknown = [c for c in channels if c not in ALL_CHANNELS]
    if unknown:
        raise ValueError(f"unknown channels {unknown}; presets: {list(CHANNEL_SETS)}, names: {ALL_CHANNELS}")
    return [c for c in ALL_CHANNELS if c in channels]


def channels_name(channels):
    """Short name for run folders: the preset name, or e.g. 'custom7'."""
    chans = resolve_channels(channels)
    for name, preset in CHANNEL_SETS.items():
        if chans == preset:
            return name
    return f"custom{len(chans)}"


NO_OFFSET_P1 = 600     # see s2_offsets
_offsets_cache = {}


def s2_offsets(data_dir):
    """DN offset (1000.0 or 0.0) of every Sentinel-2 scene in data_dir, keyed by (acquisition time, EPSG).

    L2A products from processing baseline 04.00 on store DN = 10000 * reflectance + 1000; older products have no
    offset, and this data mixes both. The files carry no processing metadata, so the offset is detected from the data,
    per scene: without the offset, dark surfaces put the blue band (B02) far below 1000; with it, hardly any valid
    value is below 1000. A scene whose 1st percentile of valid B02 values is below NO_OFFSET_P1 has no offset.
    """
    if data_dir not in _offsets_cache:
        b02 = {}
        for f in sorted(glob.glob(os.path.join(data_dir, "*", "S2", "*.tif"))):
            with rasterio.open(f) as r:
                s2 = r.read()
                scene = (os.path.basename(f).split("_")[0], r.crs.to_epsg())
            b02.setdefault(scene, []).append(s2[0][(s2 > 0).all(0)])
        offsets = {}
        for scene, v in b02.items():
            v = np.concatenate(v)
            offsets[scene] = 0.0 if v.size and np.percentile(v, 1) < NO_OFFSET_P1 else 1000.0
        _offsets_cache[data_dir] = offsets
        print(f"[INFO] Sentinel-2 scenes without the +1000 offset: "
              f"{sorted(s for s, o in offsets.items() if o == 0) or 'none'}")
    return _offsets_cache[data_dir]


def read_chip(split_dir, name):
    """All 15 channels (H x W x 15 float32), validity of each value (bool), slump mask (H x W bool)."""
    with rasterio.open(os.path.join(split_dir, "S2", name)) as r:
        s2 = r.read().astype(np.float32)
        scene = (name.split("_")[0], r.crs.to_epsg())
    with rasterio.open(os.path.join(split_dir, "S1", name)) as r:
        s1 = r.read().astype(np.float32)
    with rasterio.open(os.path.join(split_dir, "DEM", name)) as r:
        dem = r.read().astype(np.float32)
    with rasterio.open(os.path.join(split_dir, "Masks", name)) as r:
        y = r.read(1) > 0
    s2_ok = (s2 > 0).all(0)                                   # cloud-masked pixels are 0 in every band
    refl = (s2 - s2_offsets(os.path.dirname(split_dir))[scene]) / 10000.0     # offset 1000 or 0, per scene
    den = refl[6] + refl[2]
    ndvi = np.clip((refl[6] - refl[2]) / np.where(np.abs(den) < 1e-6, 1e-6, den), -1, 1)
    dem[1] = dem[1] / 300.0 - 50.0                            # relative elevation in metres
    x = np.concatenate([refl, ndvi[None], s1, dem])
    ok = np.isfinite(x)
    ok[:11] &= s2_ok
    x[~ok] = 0
    return x.transpose(1, 2, 0), ok.transpose(1, 2, 0), y


_chips_cache = {}


def list_chips(data_dir):
    """{'train': [(split_dir, chip_name), ...], 'val': [...], 'test': [...]}, split by region."""
    if data_dir not in _chips_cache:
        files = sorted(glob.glob(os.path.join(data_dir, "*", "S2", "*.tif")))
        if not files:
            raise FileNotFoundError(f"no patches in {data_dir}/*/S2/ - point --data (or config.DATA_DIR) "
                                    f"to the folder with the repaired patches (data_fixed)")
        chips = {"train": [], "val": [], "test": []}
        for f in files:
            with rasterio.open(f) as r:
                epsg = r.crs.to_epsg()
            chips[REGION_OF_EPSG[epsg]].append((os.path.dirname(os.path.dirname(f)), os.path.basename(f)))
        _chips_cache[data_dir] = chips
    return _chips_cache[data_dir]


def norm_stats(data_dir):
    """Mean / std of every channel over the valid TRAINING-region pixels (cached in <data_dir>/norm_stats.json)."""
    path = os.path.join(data_dir, "norm_stats.json")
    n_train = len(list_chips(data_dir)["train"])
    if os.path.exists(path):
        with open(path) as fh:
            s = json.load(fh)
        if s.get("channels") == ALL_CHANNELS and s.get("n_train_chips") == n_train:
            return np.array(s["mean"], np.float32), np.array(s["std"], np.float32)
    print(f"[INFO] computing normalisation statistics on the {n_train} training chips (only the first time) ...")
    C = len(ALL_CHANNELS)
    s1, s2, n = np.zeros(C), np.zeros(C), np.zeros(C)
    for split_dir, name in list_chips(data_dir)["train"]:
        x, ok, _ = read_chip(split_dir, name)
        x = x.astype(np.float64) * ok
        s1 += x.sum((0, 1))
        s2 += (x ** 2).sum((0, 1))
        n += ok.sum((0, 1))
    mean = s1 / n
    std = np.sqrt(s2 / n - mean ** 2)
    with open(path, "w") as fh:
        json.dump({"channels": ALL_CHANNELS, "n_train_chips": n_train, "mean": mean.tolist(), "std": std.tolist(),
                   "note": "training regions only, valid pixels only, Sentinel-2 offset per scene"}, fh, indent=2)
    return mean.astype(np.float32), std.astype(np.float32)


class ChipDataset:
    """One dataset for every fusion type.

    Args:
        split (str): 'train', 'val' or 'test' (region split, see top of file)
        fusion_type (str): 'early' -> one input; 'middle' / 'late' -> (Sentinel-1 + DEM, Sentinel-2 + NDVI)
        channels: preset name ('all', 's2', 'no_last5') or list of channel names
        augmentation (albumentations.Compose): training augmentation, None for val / test
        data_dir (str): folder with the repaired patches, default config.DATA_DIR

    dataset[i] -> (x, mask) for early fusion, ((x1, x2), mask) for middle / late fusion.
    """

    def __init__(self, split, fusion_type="early", channels="all", augmentation=None, data_dir=None):
        if fusion_type not in ("early", "middle", "late"):
            raise ValueError(f"fusion_type must be early, middle or late, not {fusion_type}")
        data_dir = data_dir or config.DATA_DIR
        self.split = split
        self.fusion_type = fusion_type
        self.chips = list_chips(data_dir)[split]
        self.ids = [name for _, name in self.chips]
        self.channels = resolve_channels(channels)
        self.augmentation = augmentation

        idx = [ALL_CHANNELS.index(c) for c in self.channels]
        mean, std = norm_stats(data_dir)
        self._idx, self._mean, self._std = idx, mean[idx], std[idx]

        if fusion_type == "early":
            self.inputs = [self.channels]
        else:
            self.inputs = [[c for c in self.channels if c in S1_DEM_GROUP],
                           [c for c in self.channels if c in S2_GROUP]]
            if not all(self.inputs):
                raise ValueError(f"{fusion_type} fusion needs Sentinel-1/DEM AND Sentinel-2 channels, got {self.channels}")
        self._input_idx = [[self.channels.index(c) for c in group] for group in self.inputs]

    @property
    def input_sizes(self):
        """Number of channels of each model input: [C] for early, [M (S1 + DEM), N (S2 + NDVI)] otherwise."""
        return [len(group) for group in self.inputs]

    def read(self, i):
        """Chip i without augmentation: standardised channels (H x W x C) and mask (H x W x 1)."""
        split_dir, name = self.chips[i]
        x, ok, y = read_chip(split_dir, name)
        x, ok = x[..., self._idx], ok[..., self._idx]
        x = np.where(ok, np.clip((x - self._mean) / self._std, -CLIP, CLIP), 0).astype(np.float32)
        return x, y[..., None].astype(np.float32)

    def __getitem__(self, i):
        x, mask = self.read(i)
        if self.augmentation:
            sample = self.augmentation(image=x, mask=mask)
            x, mask = sample["image"], sample["mask"]
        if self.fusion_type == "early":
            return x, mask
        return tuple(x[..., group] for group in self._input_idx), mask

    def __len__(self):
        return len(self.chips)


class DataLoader(keras.utils.Sequence):
    """Batches from a ChipDataset of any fusion type; reshuffles the chips every epoch when shuffle=True.

    batch -> (x, masks) for early fusion, ((x1, x2), masks) for middle / late fusion.
    """

    def __init__(self, dataset, batch_size=1, shuffle=False):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indexes = np.arange(len(dataset))
        self.on_epoch_end()

    def __getitem__(self, i):
        items = [self.dataset[j] for j in self.indexes[i * self.batch_size:(i + 1) * self.batch_size]]
        masks = np.stack([mask for _, mask in items])
        if self.dataset.fusion_type == "early":
            return np.stack([x for x, _ in items]), masks
        n_inputs = len(self.dataset.inputs)
        return tuple(np.stack([x[k] for x, _ in items]) for k in range(n_inputs)), masks

    def __len__(self):
        return len(self.indexes) // self.batch_size

    def on_epoch_end(self):
        if self.shuffle:
            self.indexes = np.random.permutation(len(self.dataset))


def get_data(fusion_type, batch_size, channels="all", data_dir=None, bootstrap_seed=None):
    """Training and validation loaders.

    bootstrap_seed: if given, the training chips are a bootstrap resample (bagging, Breiman 1996): as many chips as
    there are training chips, drawn with replacement with numpy.random.default_rng(bootstrap_seed), so some chips
    appear several times and about 37% not at all. Validation is unchanged.

    Returns:
        train_dataloader, val_dataloader, N, M  with  early: N = channels, M = None;
                                                 middle / late: M = S1 + DEM channels, N = S2 + NDVI channels.
    """
    train_dataset = ChipDataset("train", fusion_type, channels, utils.get_training_augmentation(), data_dir)
    val_dataset = ChipDataset("val", fusion_type, channels, None, data_dir)
    if bootstrap_seed is not None:
        n = len(train_dataset.chips)
        pick = np.random.default_rng(bootstrap_seed).integers(0, n, n)
        train_dataset.chips = [train_dataset.chips[i] for i in pick]
        train_dataset.ids = [name for _, name in train_dataset.chips]
        print(f"[INFO] bootstrap resample (seed {bootstrap_seed}): {n} training chips drawn with replacement, "
              f"{len(set(pick.tolist()))} different")
    print(f"[INFO] chips: train {len(train_dataset)}, val {len(val_dataset)} | "
          f"channels ({len(train_dataset.channels)}): {' '.join(train_dataset.channels)}")

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    sizes = train_dataset.input_sizes
    if fusion_type == "early":
        N, M = sizes[0], None
    else:
        M, N = sizes
        print(f"[INFO] input 1 (S1 + DEM): {train_dataset.inputs[0]} | input 2 (S2 + NDVI): {train_dataset.inputs[1]}")

    x, mask = train_dataloader[0]
    shapes = [x.shape] if fusion_type == "early" else [a.shape for a in x]
    expected = [(batch_size, 256, 256, c) for c in sizes]
    if shapes != expected or mask.shape != (batch_size, 256, 256, 1):
        raise ValueError(f"batch shapes {shapes} / {mask.shape}, expected {expected} / {(batch_size, 256, 256, 1)}")
    return train_dataloader, val_dataloader, N, M


def get_test_data(fusion_type, channels="all", data_dir=None):
    """Test dataset and loader (batch size 1, fixed order)."""
    test_dataset = ChipDataset("test", fusion_type, channels, None, data_dir)
    return test_dataset, DataLoader(test_dataset, batch_size=1, shuffle=False)


def denormalize(x):
    """Scale an image to 0..1 for plotting (2-98 percentile stretch)."""
    x_max = np.percentile(x, 98)
    x_min = np.percentile(x, 2)
    x = (x - x_min) / max(x_max - x_min, 1e-6)
    return x.clip(0, 1)
