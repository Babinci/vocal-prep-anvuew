# Notices

- **This program** (`src/vocal_prep_anvuew/worker.py`): GPL-3.0-or-later, see `LICENSE`.
- **Model code** in `src/vocal_prep_anvuew/_msst/models/bs_roformer/attend.py` and `bs_roformer.py`: copied unchanged
  from [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) at
  commit `1d4b3c431b37de696b3795ed2018493aacba946f`, MIT licence (`_msst/LICENSE`). The two `__init__.py` files are
  empty here; upstream's import model files this plugin doesn't use.
- **Weights** (not included; `vocal-prep models fetch --with-optional` downloads them):
  [anvuew/dereverb_room](https://huggingface.co/anvuew/dereverb_room) at revision `0b85f5b8`,
  `dereverb_room_anvuew_sdr_13.7432.ckpt`, SHA-256 `2edec521f09e26341c1923dc82c8c52dbc86478b42b9999f679535743c970cb3`,
  GPL-3.0 (model card). The GPL covers the weights and this program, not the audio you process with them.
