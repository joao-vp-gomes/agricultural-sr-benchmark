from abc import ABC, abstractmethod
import numpy as np


class SRModel(ABC):

    def __init__(self, scale: int):
        if scale not in (2, 4):
            raise ValueError("Unsupported scale")

        self.scale = scale

    @abstractmethod
    def sr(self, lr: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def learn(self, lr: np.ndarray, hr: np.ndarray) -> float:
        pass

    @abstractmethod
    def save(self, path: str):
        pass

    @abstractmethod
    def load(self, path: str):
        pass