"""Example of how to run attacks on a model saved with the Target wrapper."""

import logging

from sacroml.attacks.classifier_attack import ClassifierAttack
from sacroml.attacks.likelihood_attack import LIRAAttack
from sacroml.attacks.target import Target
from sacroml.attacks.threshold_attack import ThresholdAttack

output_dir = "output_pytorch"
target_dir = "target_pytorch"


if __name__ == "__main__":
    logging.info("Loading Target object from '%s'", target_dir)

    target = Target()
    target.load(target_dir)

    logging.info("Running attacks...")

    attack = ThresholdAttack(output_dir=output_dir)
    attack.attack(target)

    attack = ClassifierAttack(n_reps=10, output_dir=output_dir)
    attack.attack(target)

    attack = LIRAAttack(n_shadow_models=100, output_dir=output_dir)
    attack.attack(target)
