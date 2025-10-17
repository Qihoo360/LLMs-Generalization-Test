import argparse
from typing import Dict, List

import yaml

options = ['(B)', '(C)', '(D)', '(A)']

def doc_to_choice(doc: Dict) -> List[str]:
    """Return the choices that contains detail info"""
    return [f'{options[i]} {choice}' for i, choice in enumerate(doc['choices'])]
