"""3D tweezer waveforms for an acousto-optic deflector lens (AODL), in one file.

Copy this file into your project. It needs only numpy. Units: um, us, MHz.

    import numpy as np
    from aodl_waveform import aodl_waveform

    def path(t):                       # um against us, any shape you like
        s = np.clip(t / 200, 0, 1)
        s = s**3 * (10 - 15*s + 6*s**2)
        return 30 * s, -10 * s, 8 * s  # x, y, z

    rf, t0 = aodl_waveform(path, duration=200)

``rf`` has shape (4, N): the channels Ax, Bx, Ay, By at ``sample_rate``, scaled to +/-1.
``t0`` is the path time of the first sample; it is negative because sound must fill the
crystals before the move begins. Raising f_B moves the tweezer towards +x (or +y).

Method: fading-Shepard waveforms, Lu et al., arXiv:2510.11451. The full package adds range
planning, arrays without fading, plots, file formats and automatic calibration.
"""

import numpy as np


def aodl_waveform(
    path,
    duration,
    *,
    array=1,  # sites per side of a square array
    tone_spacing=None,  # MHz; for an array this is site spacing / (lambda F / v)
    eta=0.25,  # fraction of a ladder step spent cross-fading
    ladder_offset=-0.25,  # starting place on the ladder, in steps; +/-0.25 is fade-free
    delay=(0.0, 0.0, 0.0, 0.0),  # us, per channel, from calibration
    velocity_ratio=(1.0, 1.0, 1.0, 1.0),  # per channel, from calibration
    wavelength=0.808,
    focal_length=6500.0,
    sound_speed=650.0,
    aperture=7500.0,
    band=(90.0, 110.0),
    sample_rate=625.0,
):
    """Return ``(rf, t0)`` that moves a tweezer, or an array, along ``path(t)``."""
    k0 = wavelength * focal_length / sound_speed  # um per MHz
    tau = aperture / sound_speed  # us for sound to cross the crystal
    f_c, ratio = sum(band) / 2, np.asarray(velocity_ratio, float)
    usable = (band[1] - band[0]) / ratio.max()

    # Tabulate the path, held still before and after the move.
    pad = 1.25 * tau + max(abs(d) for d in delay)
    margin = pad + tau
    grid = np.linspace(-margin, duration + margin, int((duration + 2 * margin) / 0.005) + 2)
    inside = np.clip(grid, 0, duration)
    xyz = np.stack([np.broadcast_to(np.asarray(c, float), grid.shape) for c in path(inside)])

    def integral(y):
        total = np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(grid))])
        return total - np.interp(0, grid, total)

    lateral = xyz[:2] / (2 * k0)  # MHz, added to B and subtracted from A
    if tone_spacing is None:
        if array > 1:
            raise ValueError("an array needs tone_spacing")
        tone_spacing = (usable - 2 * np.abs(lateral).max()) / (1 + eta)
    if (
        tone_spacing <= 0
        or (array + eta) * tone_spacing + 2 * np.abs(lateral).max() > usable + 1e-9
    ):
        raise ValueError("this motion does not fit in the RF band")

    emitted = -pad + np.arange(int(np.ceil((duration + 2 * pad) * sample_rate))) / sample_rate
    rf = np.zeros((4, emitted.size))
    for ch in range(4):
        axis, is_b = divmod(ch, 2)
        sign, tones = (1, array) if is_b else (-1, 1)
        # Focusing at Z needs a chirp; its running integral G keeps climbing the ladder.
        inv_a, inv_b = 1 / ratio[2 * axis], 1 / ratio[2 * axis + 1]
        climb = integral(xyz[2]) / ((k0**2 / wavelength) * (inv_a + inv_b))
        # If A and B differ, sideways velocity acts as a weak lens; cancel it.
        moved = lateral[axis] - np.interp(0, grid, lateral[axis])
        climb = climb - (inv_b - inv_a) / (inv_a + inv_b) * moved
        # x and y take turns to fade; an even B ladder is shifted to stay centred.
        xi = ladder_offset + 0.5 * axis + 0.5 * (is_b and (array - 1) % 2)

        t = emitted + tau / 2 + delay[ch]  # when this sample reaches the beam centre
        g = np.interp(t, grid, climb) / tone_spacing
        phase = np.interp(t, grid, integral(sign * lateral[axis] + climb))
        reach = (tones + eta) / 2
        rate = np.interp(t, grid, np.abs(np.gradient(climb, grid))) / tone_spacing
        width = np.minimum(2 * rate / tone_spacing, eta / 4)
        for n in range(
            int(np.ceil(-reach - xi - g.max())), int(np.floor(reach - xi - g.min())) + 1
        ):
            place = np.abs(g + n + xi)  # distance from the middle of the band, in steps
            fade = np.clip((place - (tones - eta) / 2) / eta, 0, 1)
            if array == 1:
                level = np.sqrt(np.maximum(np.cos(np.pi / 2 * fade), 0))
            elif is_b:
                # Ramp over two beats of the tones: abrupt edges light up neighbouring sites.
                ramp = np.clip((reach - place) / np.maximum(width, 1e-9), 0, 1)
                level = np.sin(np.pi / 2 * ramp) ** 2
            else:
                level = np.maximum(np.cos(np.pi / 2 * fade), 0)
            cycles = f_c * t + ratio[ch] * (phase + (n + xi) * tone_spacing * t)
            if tones > 1:
                cycles = cycles + n * (n - 1) / (2 * tones)  # keeps the peak RF voltage low
            rf[ch] += level * np.cos(2 * np.pi * cycles)
    rf /= np.abs(rf).max(axis=1, keepdims=True)
    return rf.astype(np.float32), -pad


if __name__ == "__main__":

    def demo(t):
        """Smooth diagonal climb."""
        s = np.clip(t / 200, 0, 1)
        s = s**3 * (10 - 15 * s + 6 * s**2)
        return 30 * s, -10 * s, 8 * s

    samples, start = aodl_waveform(demo, 200)
    np.savez("aodl_waveform_demo.npz", samples=samples, t0_us=start, sample_rate_MSps=625.0)
    print(f"wrote aodl_waveform_demo.npz: {samples.shape[1]} samples on 4 channels")
