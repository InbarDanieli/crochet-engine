# Deploying the demo to a Hugging Face Space

The repo is already a valid Gradio Space:

| file | role |
|---|---|
| `README.md` front matter | Space config: `sdk: gradio`, `sdk_version`, `app_file: app.py` |
| `app.py` | the Gradio app |
| `requirements.txt` | runtime deps (numpy, pillow); Gradio itself comes from `sdk_version` |
| `crochet_engine/`, `examples/`, `docs/PATTERN_FORMAT.md` | used by the app at runtime |

The Space runs on the free CPU hardware; nothing needs a GPU.

**ZeroGPU Spaces** also work. ZeroGPU refuses to start an app that has no `@spaces.GPU` function, so `app.py` decorates the "compare with an image" handler with it. Building and rendering a model stay on the CPU and use no GPU quota; only image comparisons do (60 s per call at most). The `spaces` package is preinstalled on Hugging Face; locally, or wherever it is missing, the decorator does nothing.

## 1. Create the Space (by hand, on huggingface.co)

1. Sign in, then go to <https://huggingface.co/new-space>.
2. Choose an owner and a name (e.g. `crochet-engine`), **SDK: Gradio**, the blank template, hardware **CPU basic (free)**, and public or private visibility.
3. Create a write token at <https://huggingface.co/settings/tokens> (type "Write", or fine-grained with write access to that Space).

## 2. Push the code (pick one)

**A. `hf` CLI (simplest; handles the PNG files for you)**

```bash
pip install -U huggingface_hub
hf auth login                         # paste the write token
hf upload YOUR_USER/crochet-engine . . --repo-type=space \
  --exclude ".git/*" ".github/*" "tests/*" "*.egg-info/*" "**/__pycache__/*"
```

**B. Plain git**

```bash
git remote add space https://huggingface.co/spaces/YOUR_USER/crochet-engine
git push space HEAD:main              # username + write token as the password
```

The Hub rejects plain-git pushes that contain binary files (`docs/*.png`) unless they go through Xet/LFS. If the push is refused, use option A, or run `git lfs install && git lfs track "*.png"` and commit `.gitattributes` first. The Space's own repo starts with a README and `.gitattributes`; if git refuses because of that history, push with `--force` (the first time only), or use option A.

**C. Automatic sync from GitHub (optional)**

`.github/workflows/sync-to-hf-space.yml` uploads the repo to the Space on every push to `main`. In the GitHub repo settings, add:
- the secret `HF_TOKEN` (the write token)
- the variable `HF_SPACE` (e.g. `YOUR_USER/crochet-engine`)

Until both exist, the workflow skips itself.

## 3. Check it

Open `https://huggingface.co/spaces/YOUR_USER/crochet-engine` and watch the **Logs** tab while it builds (1–3 minutes). The bear example builds on load.

If the build complains about the Gradio version, edit `sdk_version` in the README front matter to a version the Space builder offers (the app was tested with 6.33.0 and uses only basic components).
