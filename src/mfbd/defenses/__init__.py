from .neural_cleanse import neural_cleanse
from .strip import strip
from .fine_pruning import fine_pruning
from .activation_clustering import activation_clustering
from .channel_probe import channel_probe
from .trigger_aware import trigger_aware
from .lrp import lrp
from .clp import clp

DEFENSES = {
    # input-space / generic single-modality baselines
    "neural_cleanse": neural_cleanse,
    "strip": strip,
    "fine_pruning": fine_pruning,
    "activation_clustering": activation_clustering,
    # channel / semantic-communication baselines from the two papers
    "channel_probe": channel_probe,
    "trigger_aware": trigger_aware,   # Sagduyu et al. 2026
    "lrp": lrp,                        # Zhou et al. (OABI) 2026
    "clp": clp,                        # OABI baseline
}

# modality of each defense
CATEGORY = {
    "neural_cleanse": "input", "strip": "input", "activation_clustering": "input",
    "channel_probe": "channel", "trigger_aware": "channel", "lrp": "channel",
    "fine_pruning": "pruning", "clp": "pruning",   # modality-agnostic (apply to both)
}


def defenses_for(combine: str):
    """Compatible defenses for a model trained with the given attack `combine`.

    input_only  -> input-space defenses + pruning
    channel_only-> channel-space defenses + pruning
    and / or    -> ALL defenses (our multi-factor model is tested against everything)
    clean       -> ALL (false-positive calibration)
    """
    if combine == "input_only":
        cats = {"input", "pruning"}
    elif combine == "channel_only":
        cats = {"channel", "pruning"}
    else:  # and, or, clean
        cats = {"input", "channel", "pruning"}
    return [name for name, cat in CATEGORY.items() if cat in cats]


__all__ = ["DEFENSES", "CATEGORY", "defenses_for", *DEFENSES.keys()]
