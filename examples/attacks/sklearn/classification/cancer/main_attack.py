"""Example of how to run attacks on a model saved with the Target wrapper."""

import logging

from sacroml.attacks.classifier_attack import ClassifierAttack
from sacroml.attacks.likelihood_attack import LIRAAttack
from sacroml.attacks.structural_attack import StructuralAttack
from sacroml.attacks.target import Target
from sacroml.attacks.threshold_attack import ThresholdAttack

output_dir = "output_rf_breast_cancer"
target_dir = "target_rf_breast_cancer"

if __name__ == "__main__":
    logging.info("Loading Target object from '%s'", target_dir)
    target = Target()
    target.load(target_dir)

    logging.info("Running threshold attack")
    attack = ThresholdAttack(output_dir=output_dir)
    attack.attack(target)

    logging.info("Running LiRA attack")
    attack = LIRAAttack(n_shadow_models=100, output_dir=output_dir)
    attack.attack(target)

    logging.info("Running classifier-based attack")
    attack = ClassifierAttack(
        n_reps=10,
        n_dummy_reps=1,
        train_beta=5,
        test_beta=2,
        p_thresh=0.05,
        test_prop=0.5,
        output_dir=output_dir,
    )
    attack.attack(target)

    logging.info("Running structural attack")
    attack = StructuralAttack(output_dir=output_dir)
    attack.attack(target)

    logging.info("Report available in directory: '%s'", output_dir)
