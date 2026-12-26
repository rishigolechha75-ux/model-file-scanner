# model-file-scanner

Shows what an AI model file would do if you loaded it, without loading it.

Many models are shared as Python pickles, which includes most `.pt`, `.bin`, `.pkl` and `.joblib`
files. A pickle isn't just data. It's a small program, and it can run anything on your computer the
moment you load it.

```
$ mfs scan model.pkl
DANGEROUS  model.pkl  (pickle)
    timeit.timeit('pass', "import os; os.mkdir('FIRED')", builtins.int, 1)
        runs Python code, in file
```

You can also point it at Hugging Face. It only downloads the part that could run code, which for a
6 GB model is about 128 KB:

```
$ mfs scan hf://openai-community/gpt2-xl/pytorch_model.bin
SAFE  hf://openai-community/gpt2-xl/pytorch_model.bin  (PyTorch (old format), read 128 KB of 6,281,132 KB)
    uses only known-safe functions: collections.OrderedDict, torch.FloatStorage, torch._utils._rebuild_tensor_v2
```

## Try it

Python 3.10 or newer. It needs nothing else, not even PyTorch.

```bash
pip install git+https://github.com/rishigolechha75-ux/model-file-scanner

mfs scan model.pt                          # a file
mfs scan models/                           # a folder
mfs scan hf://owner/model/some_file.bin    # a file on Hugging Face
mfs convert model.pt model.safetensors     # copy out just the numbers
```

`convert` gives you the same tensors in a format that can't run code.

The exit code is 0 for safe, 1 for unknown and 2 for dangerous, so you can use it in a script. `--json`
gives you all the details.

## How it works

It follows a pickle's instructions one at a time, the way Python would. When the file says "import
`os.system` and call it", it writes that down and carries on with a placeholder. Nothing is imported or
called.

Then it checks the list. Only functions known to be harmless are allowed, and anything else is reported.
It has to be that way round: `timeit`, `pty`, `cProfile` and plenty of others will all run code for you
if you ask, and nobody has the full list.

- **Safe**: everything it uses is on the list.
- **Unknown**: it uses something that isn't. That's often just a less common library, so have a look.
- **Dangerous**: it would run code, or it's built to confuse anyone checking it.

It reads PyTorch (old and new), joblib, NumPy, plain pickles, and any of those inside a zip or tar. It
also checks GGUF chat templates, Keras Lambda layers and safetensors headers. The file name is ignored.

[WALKTHROUGH.md](WALKTHROUGH.md) covers the odder parts.

## Does it work?

**Does it see everything Python would do?** I gave 400,000 random and damaged pickles to this and to
Python itself, with Python's imports replaced by a recorder. 177,070 of them tried to import or call
something, and none of that was missed. About a tenth of the files weren't compared, because they were
already flagged for a trick described in the walkthrough, and about 1% because they'd make Python use
too much memory.

**Does it catch attacks?** `bench/attacks.py` makes 38 files that run code when loaded. (All they do is
make an empty folder.) Each one really is loaded, in its own process, to prove that it works. All 38 are
reported as dangerous.

**Does it cry wolf?** I scanned a file from each of 222 popular models by 22 organisations, such as
Google, Meta and Microsoft. That's 494 GB, and it read 34 MB of it. 216 were safe, 6 were unknown and
none were dangerous. Four more took too long to fetch.

Here are the same files in three other scanners. For the real models, they got just the pickles from 219
of the files.

| | this | picklescan 1.0.5 | modelscan 0.8.8 | fickling 0.1.13 |
|---|---|---|---|---|
| 38 attacks: flagged | 38 | 33 | 24 | 30 |
| marked suspicious | 0 | 3 | 0 | 0 |
| couldn't read the file | 0 | 0 | 8 | 8 |
| passed | 0 | 2 | 6 | 0 |
| 219 real models: flagged | 0 | 0 | 0 | 217 |
| marked suspicious | 3 | 10 | 0 | 0 |

Take the attack rows with some salt. I chose the attacks, and I had them in front of me while writing
this. All four tools caught every simple attack; the differences are in roundabout ones and odd
containers. fickling warns about anything outside Python's standard library, which is why it flags
nearly every real model.

## What it can't do

- "Safe" means that loading it won't run code. The model itself could still be bad, or trained to
  misbehave.
- It can't look inside HDF5 (`.h5`), 7z, rar, lz4 or zstd files. It says "unknown" for those.
- TorchScript files contain code of their own, which it mentions but doesn't judge.
- `convert` only handles PyTorch's newer zip format.
- The list of safe functions is mine, and could have a mistake in it. It's in `mfs/policy.py`.

If you can, use safetensors, or `torch.load(..., weights_only=True)`. This is for when you can't, or
when you'd like to know what a file is up to.

## Run the checks

```bash
pip install -r requirements-dev.txt && pip install -e .
pytest                                  # 104 tests
python -m bench.fuzz --count 400000     # against Python's own unpickler
python -m bench.attacks                 # make the attack files, and load them
python -m bench.real_models             # needs the internet, about a minute
```

`bench/other_scanners.py` explains how to set up the comparison. Results are in `reports/`.

## Finding your way around

| | |
|---|---|
| `mfs/machine.py` | follows a pickle without running it. Start here |
| `mfs/policy.py` | what's allowed, and why the rest isn't |
| `mfs/scan.py` | works out what kind of file it is, and finds the pickles inside |
| `mfs/remote.py` | reads parts of a file over the internet |
| `mfs/convert.py` | copies tensors to safetensors |

MIT licensed.
