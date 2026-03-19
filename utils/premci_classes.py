# -*- coding: utf-8 -*-

from typing import Dict, List
from dataclasses import dataclass


@dataclass
class PreMCIClass:
    name: str
    description: str


CLASSES = [
    PreMCIClass(name="Normal Control", description="Health control group"),
    PreMCIClass(name="SCD", description="Subjective Cognitive Decline"),
    PreMCIClass(name="Obj-SCD", description="Objectively-defined Subtle Cognitive Decline"),
    PreMCIClass(name="EMCI", description="Early Mild Cognitive Impairment"),
    PreMCIClass(name="LMCI", description="Late Mild Cognitive Impairment"),
    PreMCIClass(name="Mild AD", description="Mild Alzheimer's Disease"),
    PreMCIClass(name="Moderate AD", description="Moderate Alzheimer's Disease"),
    PreMCIClass(name="Severe AD", description="Severe Alzheimer's Disease"),
]


def get_class_names() -> List[str]:
    return [c.name for c in CLASSES]


def get_class_by_name(name: str) -> PreMCIClass:
    for c in CLASSES:
        if c.name == name:
            return c
    raise ValueError(f"Unknown class: {name}")


def get_descriptions() -> Dict[str, str]:
    return {c.name: c.description for c in CLASSES}
