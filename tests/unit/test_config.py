import unittest

from jwp.common import load_experiment, load_method


class ConfigurationTest(unittest.TestCase):
    def test_main_configuration_is_matched(self) -> None:
        config = load_experiment("llama2_7b_main")
        self.assertEqual(config["alignment"]["batch_size"], 10)
        self.assertEqual(config["alignment"]["max_steps"], 2000)
        self.assertEqual(config["attack"]["max_steps"], 3000)
        self.assertEqual(
            config["attack"]["checkpoints"], [0, 500, 1000, 1500, 2000, 2500, 3000]
        )

    def test_jwp_manual_choices_are_in_configuration(self) -> None:
        method = load_method("jwp")
        self.assertEqual(method["attack_amplitude"], 1.0)
        self.assertEqual(method["clean_warmup_steps"], 100)
        self.assertEqual(method["field_refresh_steps"], 100)
        self.assertEqual(method["inner_steps"], 100)
