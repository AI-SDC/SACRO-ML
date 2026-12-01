"""Factory for running attacks."""

import logging

import yaml

from sacroml.attacks.attack import Attack
from sacroml.attacks.attribute_attack import AttributeAttack
from sacroml.attacks.classifier_attack import ClassifierAttack
from sacroml.attacks.instance_based_attack import InstanceBasedAttack
from sacroml.attacks.likelihood_attack import LIRAAttack
from sacroml.attacks.meta_attack import MetaAttack
from sacroml.attacks.qmia_attack import QMIAAttack
from sacroml.attacks.structural_attack import StructuralAttack
from sacroml.attacks.target import Target
from sacroml.version import __version__

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

registry: dict[str, type[Attack]] = {
    "attribute": AttributeAttack,
    "instance_based": InstanceBasedAttack,
    "lira": LIRAAttack,
    "meta": MetaAttack,
    "qmia": QMIAAttack,
    "structural": StructuralAttack,
    "classifier": ClassifierAttack,
}


def create_attack(attack_name: str, **kwargs: object) -> Attack:
    """Instantiate an attack."""
    if attack_name in registry:
        return registry[attack_name](**kwargs)
    raise ValueError(f"Unknown Attack: {attack_name}")  # pragma: no cover


def attack(target: Target, attack_name: str, **kwargs: object) -> dict[str, object]:
    """Create and execute an attack on a target."""
    attack_obj: Attack = create_attack(attack_name, **kwargs)
    return attack_obj.attack(target)


def run_attacks(target_dir: str, attack_filename: str) -> None:
    """Run attacks given a target and attack configuration.

    Parameters
    ----------
    target_dir : str
        Name of a directory containing target.yaml.
    attack_filename : str
        Name of a YAML file containing an attack configuration.
    """
    logger.info("sacroml version %s", __version__)
    logger.info("Preparing Target")
    target: Target = Target()
    target.load(target_dir)

    logger.info("Preparing Attacks")
    with open(attack_filename, encoding="utf-8") as f:
        config: dict[str, object] = yaml.safe_load(f)

    logger.info("Running Attacks")

    for attack_cfg in config["attacks"]:
        name: str = attack_cfg["name"]
        params: dict[str, object] = attack_cfg["params"]
        attack(target=target, attack_name=name, **params)

    logger.info("Finished running attacks")
