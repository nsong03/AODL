"""Move one tweezer in 3D and save the RF. Start here."""

import aodlkit as ak

path = ak.line(start=(0, 0, 0), stop=(30, -10, 8), duration=200)  # um and us
rf = ak.make_waveforms(path)

rf.save("move.npz")  # floats, for Python
rf.save("move.bin")  # interleaved int16 with a .json description, for AWG cards
print(f"{rf.samples.shape[1]} samples per channel at {rf.sample_rate:g} MS/s")
print(f"play them so that sample 0 is {-rf.t0:.1f} us before the move starts")
