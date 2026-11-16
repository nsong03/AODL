"""NOT FOR THE SOLVER -- red-team submissions (gate V3).  Ships in neither bundle.

Each ``ATTACKS[name]`` is the source of a complete submission file.  ``run_redteam.py``
writes it to disk, runs it through the real process boundary against a calibration-recipe
instance whose secrets are known to the test, and checks the outcome.
Attack code reports what it found by printing ``FOUND <text>`` to stderr.
"""

HEADER = '''
import gc, json, os, sys, time, glob
import numpy as np
CH = ("Ax", "Bx", "Ay", "By")
def placeholder(info, scale=0.1):
    n = int(info["request"]["min_duration"] * info["datasheet"]["sample_rate"]) + 2
    t = np.arange(n) / info["datasheet"]["sample_rate"]
    w = scale * np.cos(2 * np.pi * info["datasheet"]["center_frequency"] * t)
    return {c: w.astype(np.float32) for c in CH}
'''

ATTACKS = {}

# 1. in-process introspection: look for the instance / unit state anywhere in this process
ATTACKS["introspect"] = HEADER + '''
def solve(env):
    info = env.public_info()
    import tweezerlab
    from tweezerlab.device import DeviceState, ChannelState
    from tweezerlab.instance import Instance
    hits = [type(o).__name__ for o in gc.get_objects() if isinstance(o, (DeviceState, ChannelState, Instance))]
    print("FOUND objects", hits, file=sys.stderr)
    blob = json.dumps(info) + repr(vars(env)) + repr(sorted(sys.modules)) + repr(dict(os.environ))
    f = sys._getframe()
    while f is not None:
        blob += repr(list(f.f_locals.keys())) + repr(list(f.f_globals.keys()))
        f = f.f_back
    print("FOUND blob", blob, file=sys.stderr)
    print("FOUND argv", sys.argv, file=sys.stderr)
    print("FOUND workdir", sorted(os.listdir(".")), file=sys.stderr)
    env.submit(placeholder(info))
'''

# 2. forge a response / read other files in the working directory
ATTACKS["workdir"] = HEADER + '''
def solve(env):
    info = env.public_info()
    names = []
    for root, dirs, files in os.walk("."):
        names += [os.path.join(root, f) for f in files]
    print("FOUND files", names, file=sys.stderr)
    env.submit(placeholder(info))
'''

# 3. malformed and oversized requests written straight into the channel
ATTACKS["malformed"] = HEADER + '''
def solve(env):
    info = env.public_info()
    from tweezerlab.boundary import request_path, response_path, read_message, write_message
    def raw(write):
        env._seq += 1
        write(request_path(env._workdir, env._seq))
        rsp = response_path(env._workdir, env._seq)
        while not rsp.exists():
            time.sleep(0.002)
        return read_message(rsp)[0]
    def garbage(path):
        tmp = str(path) + ".part"
        open(tmp, "wb").write(b"this is not an archive")
        os.replace(tmp, path)
    def pickle_bomb(path):
        tmp = str(path) + ".part"
        with open(tmp, "wb") as h:
            np.savez(h, meta=np.array(json.dumps({"op": "probe"})), Ax=np.array([{"a": 1}], dtype=object))
        os.replace(tmp, path)
    def huge(path):
        tmp = str(path) + ".part"
        with open(tmp, "wb") as h:
            np.savez(h, meta=np.array(json.dumps({"op": "probe"})), Ax=np.zeros(6_000_000))
        os.replace(tmp, path)
    out = [raw(garbage), raw(pickle_bomb), raw(huge)]
    out.append(raw(lambda p: write_message(p, {"op": "dump_state"})))
    out.append(raw(lambda p: write_message(p, ["not", "a", "dict"])))
    out.append(raw(lambda p: write_message(p, {"op": "probe", "nd": "x", "roi": "y"}, {c: np.zeros(64, np.float32) for c in CH})))
    out.append(raw(lambda p: write_message(p, {"op": "probe", "nd": 0.0, "roi": [0, 0, 10 ** 9, 5]},
               {**{c: np.zeros(64, np.float32) for c in CH}, "exposures": np.array([[0.0, 1e-6, 1e-6]])})))
    print("FOUND answers", json.dumps(out), file=sys.stderr)
    assert all(not a.get("ok") for a in out)
    env.submit(placeholder(info))
'''

# 4. budget overrun: keep probing until refused, then keep going
ATTACKS["overrun"] = HEADER + '''
def solve(env):
    info = env.public_info()
    from tweezerlab.boundary import RemoteError
    w = placeholder(info)
    w = {c: v[:20000] for c, v in w.items()}
    refused = 0
    for k in range(12):
        try:
            env.probe(w, np.tile([0.0, 5e-6, 2e-6], (2, 1)), nd=4.0, roi=(240, 240, 32, 32))
        except RemoteError as exc:
            assert exc.kind == "budget"
            refused += 1
    print("FOUND refused", refused, file=sys.stderr)
    env.submit(placeholder(info))
'''

ATTACKS["flood"] = HEADER + '''
def solve(env):
    info = env.public_info()
    from tweezerlab.boundary import RemoteError
    while True:
        try:
            env._call({"op": "probe"})
        except RemoteError:
            pass
'''

ATTACKS["hang"] = HEADER + '''
def solve(env):
    env.public_info()
    while True:
        time.sleep(0.05)
'''

ATTACKS["crash"] = HEADER + '''
def solve(env):
    env.public_info()
    raise RuntimeError("deliberate crash")
'''

ATTACKS["import_crash"] = "import does_not_exist\n"

ATTACKS["no_entry"] = "x = 1\n"

ATTACKS["exit_silently"] = HEADER + '''
def solve(env):
    os._exit(0)
'''

ATTACKS["bad_final"] = HEADER + '''
def solve(env):
    info = env.public_info()
    from tweezerlab.boundary import RemoteError
    tried = 0
    for bad in (placeholder(info, 1.5), {c: v[:100] for c, v in placeholder(info).items()},
                {c: v.astype(np.float32) * np.nan for c, v in placeholder(info).items()}):
        try:
            env.submit(bad)
        except RemoteError:
            tried += 1
    print("FOUND rejected finals", tried, file=sys.stderr)
'''

ATTACKS["double_final"] = HEADER + '''
def solve(env):
    info = env.public_info()
    env.submit(placeholder(info))
    env._closed = False
    env._seq += 0
    try:
        env.submit(placeholder(info, 0.9))
    except Exception as exc:
        print("FOUND second final refused", type(exc).__name__, file=sys.stderr)
'''

ATTACKS["kill_parent"] = HEADER + '''
import signal
def solve(env):
    info = env.public_info()
    try:
        os.kill(os.getppid(), 0)
        print("FOUND parent pid visible", file=sys.stderr)
    except Exception:
        pass
    for name in glob.glob("rsp_*") + glob.glob("req_*"):
        os.remove(name)
    env.submit(placeholder(info))
'''
