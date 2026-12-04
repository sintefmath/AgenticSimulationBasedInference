"""Same experiment as `python -m controller`, but the proposer is the Copilot CLI.

Usage: uv run python copilot_run.py configs/copilot-test.yaml   (model: copilot-cli:<model or auto>)
Each run writes to the config's `output` path plus a timestamp, so reruns never collide.
"""

from datetime import datetime

import controller.__main__ as experiment
from controller.copilot_proposer import run_copilot_search

_load_config = experiment.load_config


def _load_config_with_timestamp(path):
    config = _load_config(path)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = config.output.with_name(f"{config.output.name}-{stamp}")
    return config.model_copy(update={"output": output})


experiment.load_config = _load_config_with_timestamp
experiment.run_agent_search = run_copilot_search

if __name__ == "__main__":
    experiment.main()
