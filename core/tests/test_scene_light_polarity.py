import numpy as np

from video.scene_light_transition import light_transition


def test_light_transition_rejects_contrast_reversal_on_independent_title_cards():
    y, x = np.mgrid[:32, :32]
    left = 38 + 22 * np.cos(x / 4) + 12 * np.sin(y / 3)
    right = 38 + 22 * np.cos(y / 4) + 12 * np.sin(x / 3)
    a, b = [np.repeat(grey[..., None], 3, axis=2).astype(np.float32) for grey in (left, right)]
    # Both pictures switch to negative contrast. The bright card between
    # them contains no visible copy of either endpoint's texture.
    sequence = [a, 188 - a, 204 - a, 222 - a, np.full_like(a, 244),
                222 - b, 204 - b, 188 - b, b]
    assert not light_transition(sequence)


def test_one_exposure_plateau_cannot_supply_two_intermediate_levels():
    rng = np.random.default_rng(13)
    a, b = [rng.uniform(20, 110, (32, 32, 3)).astype(np.float32) for _ in range(2)]
    def lightened(reference, strength):
        gain = strength / (1 - reference.mean() / 255)
        return reference + (255 - reference) * gain
    levels = [.1248, .1252]
    sequence = [a, *(lightened(a, level) for level in levels), np.full_like(a, 253),
                *(lightened(b, level) for level in reversed(levels)), b]
    assert not light_transition(sequence)
