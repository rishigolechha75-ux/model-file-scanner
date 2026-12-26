# How it works

Longer notes on the parts that aren't obvious from the code.

## A pickle is a program

This is a whole pickle:

```
c os system      import os.system and put it on the stack
( S'ls' t        put the arguments on the stack
R                call it
.                finish
```

There's no trick to it. Pickle was made to rebuild any Python object, and calling functions is how it
does that. A normal PyTorch file calls `_rebuild_tensor_v2` for every tensor.

`machine.py` has the same stack, the same memory for reused values and the same instructions as Python.
Where Python would call something, it makes a `Call` object that remembers the function and the
arguments. The rest of the file can use that object as if it were the real result. So you see
`os.system('ls')` in the report and not only `os.system`, even if the two words were stored in different
places and put together later.

## When in doubt, keep going

If Python stops at an error, whatever ran before it has already run. A file can make a scanner give up by
being broken on purpose, just after the harmful part. So what was found before an error always counts.

It's worse if the scanner stops where Python doesn't. Random testing found a case: Python accepts a
number with a zero byte in the middle, and an early version of this gave up there. Everything after it
would have been missed. The rule now is that if a value can't be understood, it becomes "unknown" and the
machine carries on.

## Two readings of one file

Newer pickles are split into frames, which tell Python how much to read at once. The C version of
Python's unpickler reads a whole frame, and if an instruction runs over the end of it, the leftover bytes
are dropped and reading continues from another place. That only happens when loading from a file. From
memory, the frames are ignored.

So a file can mean two different things. The random testing ran into this by accident, when Python did
something completely different from the scanner and tried to use 4 GB of memory. No program writes files
like that, so they're reported as dangerous without trying to work out which reading is right.

## Finding the pickles

A new PyTorch file is a zip with a pickle called `data.pkl` in it. Python's `zipfile` won't open a file
with a wrong checksum, but PyTorch will. So the zip's directory is read directly, and checksums don't
matter. Names in a zip are written twice, and if the two don't agree, that's reported too.

joblib is stranger. It writes a pickle, and in the middle of it, the raw bytes of each array. To find
where the pickle continues, you have to work out how big the array is, from its shape and type, which are
in the part of the pickle you've just read. If the array holds Python objects, there's another whole
pickle in there.

## What's on the list

`policy.py` lists the functions that PyTorch, NumPy and scikit-learn need for saving models. Leaving one
out by mistake gives an "unknown", which is annoying. Adding a bad one would be a hole.

Classes from scikit-learn, PyTorch and a few others are allowed as a group, but only to be created empty
and given their saved values, which is what pickling does. *Calling* one with arguments picked by the
file is reported, because some classes do things when you call them.

There's a list of dangerous functions as well. It's only there for the explanations. Taking something off
it would never turn a file "safe".

## Reading 128 KB of a 6 GB file

Web servers can send part of a file. `remote.py` looks like an ordinary file to the rest of the program,
but fetches 64 KB pieces when they're needed. A zip has its directory at the end, so it reads that, finds
`data.pkl`, and reads only that. In the old PyTorch format the pickles come first, so it's even less.

At first it was slow, because it also checked the name next to every tensor, and for a big model that's
hundreds of extra requests. PyTorch never runs tensor data, so it doesn't look at those any more.

## Converting

The pickle describes a tensor as a place to start, a shape, and how far to step in each direction. That's
enough to copy the numbers without PyTorch. Views that jump around, such as a transposed matrix, are
written out in normal order. The tests compare the result with PyTorch's.

## Reading

- [Python's pickle docs](https://docs.python.org/3/library/pickle.html), which start with a red warning
- [pickletools](https://docs.python.org/3/library/pickletools.html), which explains every instruction
- [Never a dill moment](https://blog.trailofbits.com/2021/03/15/never-a-dill-moment-exploiting-machine-learning-pickle-files/),
  Trail of Bits, 2021
- [safetensors](https://github.com/huggingface/safetensors), the format to use instead
