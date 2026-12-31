# Setting up Audio to Instrument on a new computer

Checked against the code on 31 Dec 2026 (version 0.1.5). The README covers the pipeline and roadmap; TESTING.md covers testing.

## What you need
- Git, and a GitHub sign-in as `Sh0tgvn45off` (repo `Sh0tgvn45off/audio-to-instrument`). Work happens on `development`; `main` is the release branch.
- Python 3.10 or newer.
- A DAW such as FL Studio to listen to the MIDI it produces. Optional.

## Get it and run it
```sh
git clone https://github.com/Sh0tgvn45off/audio-to-instrument.git
cd audio-to-instrument
git switch development
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                # installs the audio-to-midi command
audio-to-midi --help
pytest
```
Dependencies: numpy, librosa, soundfile, mido and pytest (see `requirements.txt` and `pyproject.toml`).

## Notes
- No secrets or env variables.
- CI: `.github/workflows/test.yml` runs the tests.
- Test recordings (`AUDIE_TEST_HAM_0.wav` and the `.mid`/`.csv` outputs) live in the repo root.
