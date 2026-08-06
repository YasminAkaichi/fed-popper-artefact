from dataclasses import dataclass


@dataclass
class RuleFeedback:
    is_inconsistent: bool
    is_totally_incomplete: bool