# LoboForge

ComfyUI custom nodes: batch image/prompt loading, live previews, video I/O, prompt repository, MiniMax H3 turbo helpers, and thin replacements so `workflows/H3_Turbo_batchLoop_fixed.json` runs with **core ComfyUI + LoboForge only** (no other custom node packs).

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/LoboForge/LoboForge_Comfyui_Nodes.git LoboForge
```

Restart ComfyUI (or reload custom nodes). No extra pip deps beyond ComfyUI itself.

## Folder → one video per image

`LoboForge Load Folder Images` returns an `OUTPUT_IS_LIST` fan-out (not one stacked batch tensor). MiniMax H3 `ReferenceToVideo` only uses `img[:1]` per ref socket — it does not iterate a batch dim.

For H3 folder batches:

1. Set **how_many=0** (all files) or N.
2. Prefer **filename_text_extension=false** (stem only).
3. Wire **LoboForge Save Video (Named)** to the encoded `VIDEO` + `filename_text` so each item writes `output/video/H3_batch/<stem>_#####_.mp4`.

See `workflows/H3_Turbo_batchLoop_fixed.json`.

## Last saved reference image

`LoboForge Save Last Image` writes a PNG under the ComfyUI output directory (same `prefix_#####_.png` naming as Save Image) and updates the fixed file `output/loboforge_last_image.txt`. That text file stores the saved filename plus the path relative to the output directory, and always names the last image written when a batch saves several files.

`LoboForge Load Last Image` reads `loboforge_last_image.txt` and loads that image. Use it to reuse a reference from an earlier step (for example the image created in step 1) when rerunning a later step, without recreating the reference. An optional `image` input is used only when no saved image is on disk (for example the first run, before the pointer file exists). If a saved image exists, the node loads that file and ignores the optional input. If neither is available, the node raises an error.

Both nodes show the image on the node with ComfyUI's built-in `ui.images` preview (the same display Save Image and Preview Image use). Save previews the PNG it just wrote. Load previews the image named by the pointer.

## H3 batch workflow deps

That workflow uses built-in MiniMax-H3 / sampler / video nodes plus LoboForge batch/save/encode helpers. Community packs that used to be required (rgthree, KJNodes, Lokken, ControlFlowUtils, NVIDIA RTX, H3 PowerLoRA stack, community 3D latent upscaler) are replaced by core nodes or LoboForge stand-ins in `workflow_compat.py`.
