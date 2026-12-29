"""Download the Matbench experimental band gap set and build composition features."""
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
from matminer.featurizers.composition import ElementProperty, Stoichiometry, ValenceOrbital
from matminer.featurizers.base import MultipleFeaturizer
from pymatgen.core import Composition

DATA = Path(__file__).resolve().parent.parent / "data"
URL = ("https://raw.githubusercontent.com/anthony-wang/CrabNet/"
       "457b4d4835737ecbe4dd33e53174bd818bd82143/data/matbench/expt_gap.csv")
SHA256 = "3de82c37f1db3ab9bbd92366c96633f131913ded5db0969eb36216bdd11cef2f"


def load():
    """Return (features, band gaps in eV, chemical systems such as 'Ga-In-N')."""
    DATA.mkdir(exist_ok=True)
    raw, cache = DATA / "expt_gap.csv", DATA / "features.pkl"
    if not raw.exists():
        content = urllib.request.urlopen(URL, timeout=60).read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise RuntimeError("downloaded file does not match the expected checksum")
        raw.write_bytes(content)
    table = pd.read_csv(raw, keep_default_na=False)
    table["target"] = table["target"].astype(float)
    compositions = [Composition(formula) for formula in table["formula"]]
    if cache.exists():
        features = pd.read_pickle(cache)
    else:
        featurizer = MultipleFeaturizer([ElementProperty.from_preset("magpie", impute_nan=True),
                                         Stoichiometry(), ValenceOrbital(impute_nan=True)])
        featurizer.set_n_jobs(1)
        features = pd.DataFrame([featurizer.featurize(c) for c in compositions],
                                columns=featurizer.feature_labels())
        features.to_pickle(cache)
    return features, table["target"], pd.Series([c.chemical_system for c in compositions])
