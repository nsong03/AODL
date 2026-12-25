import numpy as np
import pytest

from aodlkit import AODLConfig

SENSOR = (800, 800)  # a cropped sensor keeps the simulation quick


@pytest.fixture(scope="session")
def bench():
    return AODLConfig.camera_bench()


def centroid(image):
    """(x, y) of the bright spot relative to the sensor centre [px]."""
    rows, cols = np.indices(image.shape)
    w = np.where(image > 0.3 * image.max(), image, 0)
    return np.array(
        [
            (w * cols).sum() / w.sum() - image.shape[1] / 2,
            (w * rows).sum() / w.sum() - image.shape[0] / 2,
        ]
    )
