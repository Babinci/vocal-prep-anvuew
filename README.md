# vocal-prep-anvuew

The optional room-dereverb stage of [vocal-prep](https://github.com/Babinci/vocal-prep), packaged on its own because
its model weights ([anvuew/dereverb_room](https://huggingface.co/anvuew/dereverb_room)) are **GPL-3.0** and
vocal-prep itself is Apache-2.0.

vocal-prep runs this program as a separate process (`runtimes.anvuew_cmd: vocal-prep-anvuew` in its config). It
writes the take to a WAV file, hands over a small jobs file, and reads the result back; no code is imported across
that boundary. Without this plugin vocal-prep still runs: its `anvuew_dereverb` stage is skipped, and the manifest
says so.

```bash
git clone https://github.com/Babinci/vocal-prep-anvuew.git
uv tool install ./vocal-prep-anvuew          # puts `vocal-prep-anvuew` on PATH (CUDA torch: see below)
vocal-prep models fetch --with-optional      # downloads the GPL weights, SHA-256 checked
```

For a GPU build of torch, install with `uv tool install --index https://download.pytorch.org/whl/cu130 ./vocal-prep-anvuew`
(or the index matching your CUDA). Without a GPU the stage runs on the CPU, slowly (about real time).

The processed audio is yours: the GPL applies to this program and the weights, not to their output.

Licences: see `NOTICE.md`.
