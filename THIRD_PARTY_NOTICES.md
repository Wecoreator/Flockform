# Third-party notices

Flockform itself is released under the [MIT licence](LICENSE). It depends on the software,
models and data listed below, each under its own licence. This list covers direct
dependencies; their own dependencies carry their own licences. Check a package's metadata
for the authoritative text. Web package licences were read from `web/node_modules/*/package.json`
for the versions locked in `web/package-lock.json`.

## Python packages, base install

Used by synthesis, the static export and the database layer (`pip install flockform`).

| Package | Licence | Notes |
| --- | --- | --- |
| [numpy](https://numpy.org/) | BSD-3-Clause | |
| [Pillow](https://python-pillow.org/) | MIT-CMU (HPND) | |
| [opencv-python-headless](https://github.com/opencv/opencv-python) | Apache-2.0 | The wheels bundle FFmpeg libraries under the LGPL. |
| [PyYAML](https://pyyaml.org/) | MIT | |
| [tqdm](https://tqdm.github.io/) | MPL-2.0 AND MIT | |
| [psycopg](https://www.psycopg.org/) (`psycopg[binary]`) | LGPL-3.0-only | Used as a dynamically imported library, not modified or bundled in Flockform. The binary wheels include libpq and OpenSSL under their own licences. |
| [python-dotenv](https://github.com/theskumar/python-dotenv) | BSD-3-Clause | |

## Python packages, `ingestion` extra

Used only by the offline ingestion pipeline (`pip install "flockform[ingestion]"`).

| Package | Licence |
| --- | --- |
| [torch](https://pytorch.org/) | BSD-3-Clause-style (PyTorch licence) |
| [torchvision](https://github.com/pytorch/vision) | BSD-3-Clause |
| [transformers](https://github.com/huggingface/transformers) | Apache-2.0 |
| [huggingface-hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 |
| [safetensors](https://github.com/huggingface/safetensors) | Apache-2.0 |
| [einops](https://github.com/arogozhnikov/einops) | MIT |
| [kornia](https://github.com/kornia/kornia) | Apache-2.0 |
| [timm](https://github.com/huggingface/pytorch-image-models) | Apache-2.0 |
| [requests](https://requests.readthedocs.io/) | Apache-2.0 |

The CUDA builds of PyTorch ship NVIDIA runtime libraries under NVIDIA's own licence terms.

## Python development tools, `dev` extra

| Package | Licence |
| --- | --- |
| [pytest](https://pytest.org/) | MIT |
| [ruff](https://github.com/astral-sh/ruff) | MIT |

## Website (runtime, shipped in the built site)

| Package | Version | Licence |
| --- | --- | --- |
| [react](https://react.dev/) | 19.3.0 | MIT |
| [react-dom](https://react.dev/) | 19.3.0 | MIT |
| [maplibre-gl](https://maplibre.org/) | 6.14.0 | BSD-3-Clause |
| [pyodide](https://pyodide.org/) | 0.29.5 | MPL-2.0 |

Pyodide's runtime (`pyodide.asm.js`, `pyodide.asm.wasm`, the Python standard library
archive) and the following Pyodide-built wheels are served unmodified by the site. They are
copied from the `pyodide` npm package or from `cdn.jsdelivr.net/pyodide/` by
`web/scripts/vendor-pyodide.mjs`, and are not committed to this repository:

| Wheel | Version | Licence |
| --- | --- | --- |
| numpy | 2.2.5 | BSD-3-Clause |
| opencv-python | 4.11.0.86 | Apache-2.0 |
| pillow | 11.3.0 | MIT-CMU (HPND) |
| tqdm | 4.67.1 | MPL-2.0 AND MIT |

The Python modules in `flockform/` that run inside Pyodide are Flockform's own code (MIT).

## Website (build and development only, not shipped)

| Package | Version | Licence |
| --- | --- | --- |
| [vite](https://vite.dev/) | 6.4.4 | MIT |
| [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react) | 4.7.0 | MIT |
| [typescript](https://www.typescriptlang.org/) | 5.9.3 | Apache-2.0 |
| [gh-pages](https://github.com/tschaub/gh-pages) | 6.3.0 | MIT |
| [@types/react](https://github.com/DefinitelyTyped/DefinitelyTyped), `@types/react-dom`, `@types/geojson`, `@types/node` | see lockfile | MIT |

## Models

The models are downloaded from Hugging Face at runtime by the ingestion pipeline. They are
**not** redistributed in this repository or on the website. Each is pinned to an exact
commit in [`flockform/config.yaml`](flockform/config.yaml).

| Model | Licence | Pinned revision |
| --- | --- | --- |
| [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) (GroundingDINO, tiny) | Apache-2.0 | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) (CLIP ViT-B/32) | MIT | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) (BiRefNet) | MIT | `e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4` |

BiRefNet is loaded with `trust_remote_code=True`: the model's Python code is downloaded from
its Hugging Face repository and executed. The pinned revision above limits this to a
specific, reviewed commit; review the code before changing the revision.

## Map

- Map tiles and style: [OpenFreeMap](https://openfreemap.org/) (`positron` style), fetched
  by the visitor's browser from `tiles.openfreemap.org`.
- Map data: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), licensed
  under the [Open Database Licence (ODbL)](https://opendatacommons.org/licenses/odbl/).

The site displays the required attribution.

## Photo data

The tag masks published with the site are derived from photos, some of them imagery from
[Mapillary](https://www.mapillary.com/) contributors, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and some of them the
author's own photos. The derived mask data is therefore offered under CC BY-SA 4.0 with
attribution "Imagery © Mapillary contributors". See the
[README](README.md#data-and-licences). The original photos are never published.
