"""Static MD Scores for the Dynamat benchmark.

MD Score is the project's combined MD-performance score reconstructed from
the original CMDS inputs after excluding its computational-cost component.
It is intentionally named separately from CMDS.
"""

# Canonical names used by the new dynamat runner.
MODEL_NAMES = (
    "eSEN",
    "ORB",
    "DPA4",
    "NequIP",
    "MACE",
    "SevenNet",
    "Nequix",
    "CHGNet",
)

# Explicit entries prevent an accidental fallback to legacy CPS or
# single-structure RDF/MSD values.
MD_SCORES = {
    "eSEN": {"md_score": 0.746},
    "ORB": {"md_score": 0.697},
    "DPA4": {"md_score": 0.765},
    "NequIP": {"md_score": 0.711},
    "MACE": {"md_score": 0.664},
    "SevenNet": {"md_score": 0.723},
    "Nequix": {"md_score": 0.653},
    "CHGNet": {"md_score": 0.641},
}


def get_metrics(model_name):
    """Return the hard-coded MD Score for a canonical model name."""
    if model_name not in MD_SCORES:
        raise KeyError(f"No dynamat metric entry for {model_name}")
    return dict(MD_SCORES[model_name])
