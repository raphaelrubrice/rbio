"""Shared prompt constants for the rbio_dual experiment.

Single source of truth for the system prompt and the brief-reasoning addenda,
used by both GRPO training (rbio_dual.py) and SFT trace generation
(generate_sft_traces.py). Keeping them here prevents the teacher (SFT) prompts
from drifting away from the student (GRPO) prompts.
"""

THINK_BRIEF_PRIMARY = (
    "\nWhen reasoning, use exactly 2 steps:\n"
    "1) In 1 sentence only: recall what the perturbed gene and the monitored gene do. Do not elaborate.\n"
    "2) In 1 sentence only: state whether perturbation of one would affect the other. Do not elaborate.\n"
    "Then immediately write your answer."
)

THINK_BRIEF_DUAL = (
    "When reasoning, follow exactly these 3 steps in your <think> block:\n"
    "1) In 1 sentence only: recall the key function of the perturbed gene. Do not elaborate.\n"
    "2) In 1 sentence only: recall what the neighbor genes suggest about the mysterious gene. Do not elaborate.\n"
    "3) In 1 sentence only: state your principled choice from the candidate list and why. Do not elaborate.\n"
    "Then immediately write your answer."
)

SYSTEM_PROMPT = (
    "A conversation between User and Biologist. The user asks a question, and the Biologist "
    "solves it. The biologist first thinks about the reasoning process in the mind and then "
    "provides the user with the answer. The reasoning process and answer are enclosed within "
    "<think> </think> and <answer> </answer> tags, respectively. Exemple: \n"
    "<think> \n"
    "your reasoning process here..\n"
    "</think> \n"
    "<answer> your answer here.. </answer>"
)
